"""Exact scene-filtered cosine retrieval with two documented aggregation modes."""
from collections import defaultdict
import numpy as np
from .store import unit_vector

AGGREGATIONS={'mean_similarity','mean_embedding'}


def rank_vectors(query_vector, vectors, aggregation='mean_similarity', top_k=None):
    if aggregation not in AGGREGATIONS:
        raise ValueError('Unknown multi-view aggregation')
    if top_k is not None and (not isinstance(top_k,int) or isinstance(top_k,bool) or top_k<1):
        raise ValueError('top_k must be positive or null (all objects)')
    query=unit_vector(query_vector)
    groups=defaultdict(list)
    for row in vectors:
        vector=unit_vector(row['vector'],len(query))
        groups[(row['scene_id'],row['object_id'])].append((row,vector))
    results=[]
    for (scene_id,object_id),views in groups.items():
        matrix=np.stack([v for _,v in views])
        scores=matrix@query
        score=float(scores.mean()) if aggregation=='mean_similarity' else float(unit_vector(matrix.mean(axis=0))@query)
        results.append({'scene_id':scene_id,'object_id':object_id,'clip_similarity':score,'view_count':len(views),
            'view_similarities':[{'view_id':row['view_id'],'similarity':float(s)} for (row,_),s in zip(views,scores)]})
    results.sort(key=lambda r:(-r['clip_similarity'],r['scene_id'],r['object_id']))
    for rank,row in enumerate(results,1):
        row['clip_rank']=rank
    return results if top_k is None else results[:top_k]


def retrieve_objects(store, encoder, query, scene_id=None, top_k=None, model_id=None, aggregation='mean_similarity'):
    if not isinstance(query,str) or not query.strip():
        raise ValueError('A nonempty query is required')
    model_id=model_id or encoder.model_id
    if model_id != encoder.model_id:
        raise ValueError('Query encoder/checkpoint differs from stored model ID')
    model=store.model(model_id)
    query_vector=unit_vector(encoder.encode_text(query),model['dimension'])
    results=rank_vectors(query_vector,store.vectors(model_id,scene_id),aggregation,top_k)
    for row in results:
        row.update(model_id=model_id,embedding_dimension=model['dimension'],aggregation=aggregation)
    return results
