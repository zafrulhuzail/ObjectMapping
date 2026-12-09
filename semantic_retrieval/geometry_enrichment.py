"""Attach the existing geometry_analysis module to archived retrieval records."""
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from .features import feature
from .store import canonical


def enrich_geometry(store, scene_id, output):
    # Keep heavy geometry dependencies out of normal database/search startup.
    from geometry_analysis.analysis import analyze
    from geometry_analysis.config import AnalysisConfig
    import geometry_analysis
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    module_root=Path(geometry_analysis.__file__).parent
    module_hash=hashlib.sha256(b''.join(p.name.encode()+p.read_bytes() for p in sorted(module_root.glob('*.py')))).hexdigest()
    rows=[]
    objects=store.objects(scene_id)
    for number,obj in enumerate(objects,1):
        oid=obj['object_id'];saved=store.evidence(scene_id,oid)
        features=copy.deepcopy(saved['features']);raw=copy.deepcopy(saved['raw'])
        record={'scene_id':scene_id,'object_id':oid,'status':'unavailable'}
        try:
            source=Path(raw.get('object',{}).get('source_metadata',''))
            if not source.is_file():raise ValueError('Original mesh export unavailable. No geometry inferred from a name or bounding box.')
            data=json.loads(source.read_text(encoding='utf-8-sig'))
            expected=raw['object'].get('original_runtime_id')
            if expected is not None and str(data.get('runtime_object_id'))!=str(expected):raise ValueError('Original mesh export ID changed')
            source_sha=hashlib.sha256(source.read_bytes()).hexdigest()
            group=raw.get('retrieval_grouping',{})
            if group.get('metadata_sha256') and group['metadata_sha256']!=source_sha:
                raise ValueError('Mesh metadata changed after grouping. Re-export/reindex before enrichment.')
            space=features.get('geometry',{}).get('coordinate_space',{}).get('value')
            if space not in {'world','local'}:raise ValueError('Mesh coordinate space is not established')
            config=AnalysisConfig(space=space)
            # Analyze shape, not global position or semantic names. Translation
            # is removed from world transforms because analysis centers the mesh.
            # Rotation/scale are retained. Mesh-local records stay mesh-local.
            payload={'vertices':data['vertices'],'submeshes':[
                {'indices':p['indices'],'topology':p['topology']} for p in data['submeshes']],
                'runtime_object_id':'Object_001'}
            if space=='world':
                matrix=copy.deepcopy(data['local_to_world'])
                for key in ('e03','e13','e23'):matrix[key]=0.0
                payload['local_to_world']=matrix
            cache_key=hashlib.sha256(canonical({'mesh':payload,'config':asdict(config),'module':module_hash}).encode()).hexdigest()
            folder=output/'analysis-cache'/cache_key
            full_path=folder/'geometry-full.json';compact_path=folder/'geometry-compact.json'
            reused=full_path.exists() and compact_path.exists()
            if reused:
                full=json.loads(full_path.read_text());compact=json.loads(compact_path.read_text())
            else:
                full,compact,_=analyze(payload,config)
                folder.mkdir(parents=True,exist_ok=True)
                full_path.write_text(json.dumps(full,indent=2),encoding='utf-8')
                compact_path.write_text(json.dumps(compact,indent=2),encoding='utf-8')
                (folder/'analysis-input.json').write_text(json.dumps(payload),encoding='utf-8')
                (folder/'provenance.json').write_text(json.dumps({'module_sha256':module_hash,'configuration':asdict(config),'cache_key':cache_key},indent=2),encoding='utf-8')
            refs=[str(source),str(full_path)]
            features.setdefault('geometry',{}).update({
                'analysis_measured':feature(compact['measured'],'geometry_analysis','Existing geometry_analysis.analyze compact measurements, after mesh cleaning. Same configured frame as retrieval geometry.','derived',refs),
                'analysis_heuristics':feature(compact['heuristics'],'geometry_analysis','Existing geometry_analysis cross-section, protrusion and void heuristics. Candidate structures, not verified anatomy or identity.','heuristic',refs),
                'analysis_warning_count':feature(len(full['analysis_warnings']),'geometry_analysis','Count of existing module analysis warnings. Full warnings retained privately.','derived',refs)})
            record.update(status='complete',source_metadata=str(source.resolve()),source_sha256=source_sha,
                analysis_space=space,translation_removed_for_shape_analysis=True,
                module_sha256=module_hash,configuration=asdict(config),cache_key=cache_key,reused_analysis=reused,
                full_file=str(full_path),compact_file=str(compact_path),
                compact=compact,warnings=full['analysis_warnings'])
        except Exception as error:
            record['error']=str(error)
            for name in ('analysis_measured','analysis_heuristics','analysis_warning_count'):
                features.setdefault('geometry',{})[name]=feature(None,'geometry_analysis','Detailed geometry analysis failed or unavailable. No shape guessed.','unavailable',[])
        raw['detailed_geometry_analysis']=record
        store.put_evidence(scene_id,oid,features,raw)
        rows.append(record)
        (output/'object-analysis-index.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
        print(f'Geometry {number}/{len(objects)}: {record["status"]}',flush=True)
    summary={'scene_id':scene_id,'objects':len(rows),'complete':sum(r['status']=='complete' for r in rows),
             'unavailable':sum(r['status']!='complete' for r in rows),'output':str(output),'module_sha256':module_hash}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary
