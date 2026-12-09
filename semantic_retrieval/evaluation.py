"""Query-to-object relevance evaluation, isolated from prediction generation."""
import csv
import json
from pathlib import Path
import statistics


def metrics_for_ranking(object_ids, relevant, candidate_ids=None):
    relevant=set(relevant)
    if len(set(object_ids))!=len(object_ids):raise ValueError('Duplicate IDs in evaluated ranking')
    if not relevant:
        return {key:None for key in ['recall_at_1','recall_at_5','hit_at_1','mrr','candidate_recall_before_reranking']}
    first=next((i for i,oid in enumerate(object_ids,1) if oid in relevant),None)
    return {'recall_at_1':len(set(object_ids[:1])&relevant)/len(relevant),
        'recall_at_5':len(set(object_ids[:5])&relevant)/len(relevant),
        'hit_at_1':int(bool(object_ids) and object_ids[0] in relevant),
        'mrr':1/first if first else 0,
        'candidate_recall_before_reranking':len(set(candidate_ids if candidate_ids is not None else object_ids)&relevant)/len(relevant)}


def aggregate(rows):
    if not rows:return {'queries':0}
    keys=['recall_at_1','recall_at_5','hit_at_1','mrr','candidate_recall_before_reranking']
    accepted=[r for r in rows if r['accepted']]
    attempted=[r for r in rows if r['gemma_attempted']]
    successful=[r for r in attempted if r['reranking_stage']=='complete']
    ambiguous=[r for r in rows if r['visually_ambiguous']]
    average=lambda subset,key:statistics.mean(r['metrics'][key] for r in subset if r['metrics'][key] is not None) if any(r['metrics'][key] is not None for r in subset) else None
    return {'queries':len(rows),'queries_with_relevant_objects':sum(r['metrics']['recall_at_1'] is not None for r in rows),**{key:average(rows,key) for key in keys},
        'visually_ambiguous_top1_rate':average(ambiguous,'hit_at_1'),
        'acceptance_coverage':len(accepted)/len(rows),
        'error_rate_among_accepted':statistics.mean(not r['accepted_correct'] for r in accepted) if accepted else None,
        'gemma_reranking_failure_rate':sum(r['reranking_stage']!='complete' for r in attempted)/len(attempted) if attempted else None,
        'mean_gemma_latency_seconds':statistics.mean(r['reranking_latency_seconds'] for r in attempted) if attempted else None,
        'mean_end_to_end_latency_seconds':statistics.mean(r['end_to_end_latency_seconds'] for r in rows),
        'successful_rerank_only_mrr':average(successful,'mrr'),
        'candidate_set_missing_all_relevant_rate':statistics.mean(r['metrics']['candidate_recall_before_reranking']==0 for r in rows if r['metrics']['candidate_recall_before_reranking'] is not None) if any(r['metrics']['candidate_recall_before_reranking'] is not None for r in rows) else None}


def evaluate(service, dataset, configurations, output, split='test', repeats=1):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if repeats<1:raise ValueError('repeats must be positive')
    queries=[q for q in dataset['queries'] if q.get('split','test')==split]
    if not queries:raise ValueError('No queries in selected held-out/evaluation split')
    if len({q['query_id'] for q in queries})!=len(queries):raise ValueError('Duplicate query IDs')
    scene_splits={}
    for query in dataset['queries']:
        if not isinstance(query.get('scene_id'),str) or not query['scene_id']:raise ValueError('Evaluation requires an explicit scene per query')
        if not isinstance(query.get('relevant_object_ids'),list) or not all(isinstance(oid,str) for oid in query['relevant_object_ids']):raise ValueError('Invalid evaluation-only relevance judgments')
        current=query.get('split','test');scene=query['scene_id']
        if scene in scene_splits and scene_splits[scene]!=current:raise ValueError('Scene overlaps evaluation splits. Use held-out scenes or explicitly separate datasets for exploratory within-scene tests.')
        scene_splits[scene]=current
    all_rows=[];initial_by_query={};fingerprints={}
    for configuration in configurations:
        for repeat in range(repeats):
            for query in queries:
                # Only query text, scene filter and inference config enter the service.
                # Relevance judgments and ambiguity flags are consumed AFTER prediction.
                options={k:v for k,v in configuration.items() if k!='name'}
                result=service.search_semantic_objects(query['query'],scene_id=query['scene_id'],**options)
                key=(query['query_id'],options.get('retrieval_mode','clip'))
                fingerprint=result['dataset_fingerprint']
                if key in fingerprints and fingerprints[key]!=fingerprint:raise ValueError('Dataset/checkpoint changed between ablations')
                fingerprints[key]=fingerprint
                initial=[r['object_id'] for r in result['initial_results']]
                if options.get('retrieval_mode','clip')=='clip':
                    if key in initial_by_query and initial_by_query[key]!=initial:raise ValueError('CLIP candidate ranking changed between ablations')
                    initial_by_query[key]=initial
                reranked=[r['object_id'] for r in result['reranked_results']]
                ranking=reranked if result['reranking_stage']=='complete' else initial
                best=result['best_match'].get('object_id')
                accepted=result['best_match']['status']=='possible_match' and best is not None
                relevant=query['relevant_object_ids']
                candidates=[r['object_id'] for r in result['candidate_pool']]
                row={'configuration':configuration['name'],'query_id':query['query_id'],'repeat':repeat,
                    'metrics':metrics_for_ranking(ranking,relevant,candidates),'visually_ambiguous':bool(query.get('visually_ambiguous',False)),
                    'accepted':accepted,'accepted_correct':best in relevant if accepted else None,
                    'gemma_attempted':options.get('reranking_mode','gemma')=='gemma' and result['config']['evidence_mode']!='A',
                    'reranking_stage':result['reranking_stage'],'reranking_latency_seconds':result.get('reranking_latency_seconds',0),
                    'end_to_end_latency_seconds':result['end_to_end_latency_seconds'],'prediction':result,
                    'evaluation_only_relevant_ids':relevant,'ranking_policy':'Valid rerank when available, otherwise explicitly marked CLIP baseline.'}
                all_rows.append(row)
                (output/'per-query.json').write_text(json.dumps(all_rows,indent=2),encoding='utf-8')
    summary={c['name']:aggregate([r for r in all_rows if r['configuration']==c['name']]) for c in configurations}
    (output/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (output/'evaluation-config.json').write_text(json.dumps({'split':split,'repeats':repeats,'configurations':configurations,
        'notes':['Relevance data never sent to inference.','Recall@k is fraction of relevant IDs retrieved, not hit rate.','possible_match is an unverified model selection, not confirmed identity.','Ablations must use the same explicit top_k/model/aggregation for controlled CLIP comparisons.','Metadata-only has a different all-object candidate policy and is reported separately.']},indent=2),encoding='utf-8')
    with (output/'metrics.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['configuration',*next(iter(summary.values())).keys()]);writer.writeheader()
        for name,metrics in summary.items():writer.writerow({'configuration':name,**metrics})
    from .report import write_report
    write_report(output,service.store)
    return summary
