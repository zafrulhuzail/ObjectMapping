"""Readable evaluation report, with original names restored only after inference."""
import html
import json
from pathlib import Path


def write_report(folder, store=None):
    folder=Path(folder)
    rows=json.loads((folder/'per-query.json').read_text(encoding='utf-8'))
    metrics=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
    def label(row):
        oid=row['object_id'];name=None
        if store is not None:
            raw=store.evidence(row['scene_id'],oid)['raw']
            obj=raw.get('object',{})
            name=obj.get('original_object_name_NOT_FOR_INFERENCE') or obj.get('raw_unity_item',{}).get('name')
        return html.escape((str(name)+' | ' if name else '')+oid)
    summary=[]
    for name,value in metrics.items():
        summary.append('<tr><td>'+html.escape(name)+'</td>'+''.join('<td>'+html.escape(str(value.get(key)))+'</td>' for key in ['recall_at_1','recall_at_5','mrr','acceptance_coverage','error_rate_among_accepted','gemma_reranking_failure_rate'])+'</tr>')
    details=[]
    for row in rows:
        result=row['prediction']
        initial='<br>'.join(str(r['clip_rank'])+'. '+label(r)+' — '+format(r['clip_similarity'],'.4f') for r in result['initial_results'])
        reranked='<br>'.join(str(r['rank'])+'. '+label(r) for r in result['reranked_results']) or html.escape(result.get('reranking_error','No reranking requested'))
        payload=html.escape(json.dumps(result,indent=2))
        details.append('<section><h2>'+html.escape(row['configuration']+' · '+row['query_id']+' · '+result['query'])+'</h2><p>Stage: '+html.escape(result['reranking_stage'])+'. Selection status: '+html.escape(result['best_match']['status'])+'</p><table><tr><th>Original CLIP ranking</th><th>Validated Gemma ranking</th></tr><tr><td>'+initial+'</td><td>'+reranked+'</td></tr></table><details><summary>Full result and audit location</summary><pre>'+payload+'</pre></details></section>')
    page='<!doctype html><meta charset="utf-8"><title>Semantic retrieval comparison</title><style>body{font:16px system-ui;margin:30px;color:#183044}td,th{padding:10px;border-bottom:1px solid #ccd;vertical-align:top;text-align:left;overflow-wrap:anywhere}table{width:100%;table-layout:fixed}pre{white-space:pre-wrap;overflow-wrap:anywhere}section{border-top:1px solid #ccd;margin:22px 0}h2{font-size:19px}</style><h1>CLIP retrieval and metadata reranking</h1><p>Gemma explanations are unverified hypotheses. Missing/invalid Gemma results retain the original CLIP baseline explicitly. Names shown here are restored locally after inference.</p><p><a href="metrics.json">Metrics JSON</a> · <a href="metrics.csv">Metrics CSV</a> · <a href="per-query.json">Per-query data</a></p><table><tr><th>Mode</th><th>Recall@1</th><th>Recall@5</th><th>MRR</th><th>Selection coverage</th><th>Error among selections</th><th>Rerank failure rate</th></tr>'+''.join(summary)+'</table>'+''.join(details)
    (folder/'report.html').write_text(page,encoding='utf-8')
    return folder/'report.html'
