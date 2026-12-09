"""Index existing Unity exports and run reproducible CLIP/Gemma object retrieval."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
from semantic_retrieval import SemanticStore,SemanticSearchService
from semantic_retrieval.clip_adapter import ExistingClipEncoder
from semantic_retrieval.ollama import OllamaJSONClient
from semantic_retrieval.indexing import index_manifest,import_unity_bundle,load

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settings',type=Path,default=ROOT/'mapping-settings.json')
    parser.add_argument('--db',type=Path,default=ROOT/'data/office/objects.sqlite3')
    parser.add_argument('--audit-root',type=Path,default=ROOT/'results')
    commands=parser.add_subparsers(dest='command',required=True)
    commands.add_parser('init')
    index=commands.add_parser('index');index.add_argument('manifest',type=Path);index.add_argument('--encode',action='store_true')
    combined=commands.add_parser('build-combined');combined.add_argument('--scene-id');combined.add_argument('--output',type=Path)
    groups=commands.add_parser('group-archive');groups.add_argument('--metadata',type=Path,required=True);groups.add_argument('--scene-id',required=True);groups.add_argument('--output',type=Path,required=True)
    bundle=commands.add_parser('import-bundle');bundle.add_argument('bundle',type=Path);bundle.add_argument('--interactions',type=Path)
    export=commands.add_parser('request-unity-export');export.add_argument('--unity-project',type=Path,required=True);export.add_argument('--scene',required=True);export.add_argument('--output',type=Path,required=True);export.add_argument('--max-objects',type=int,default=0)
    search=commands.add_parser('search');search.add_argument('query');search.add_argument('--scene-id');search.add_argument('--top-k',type=int)
    search.add_argument('--evidence-mode',choices=list('ABCDE'),default='A');search.add_argument('--aggregation',choices=['mean_similarity','mean_embedding'],default='mean_similarity')
    search.add_argument('--reranking',choices=['none','gemma'],default='gemma');search.add_argument('--retrieval',choices=['clip','metadata_only'],default='clip')
    search.add_argument('--hide-clip-scores',action='store_true');search.add_argument('--images',action='store_true');search.add_argument('--sources',nargs='*',choices=['geometry','appearance','context','interactions'])
    search.add_argument('--timeout',type=int,default=180)
    search.add_argument('--group-appearance',action='store_true')
    search.add_argument('--geometry-evidence',choices=['detailed','basic','all'],default='detailed')
    search.add_argument('--image-representation',choices=['individual','combined_5view'],default='individual')
    search.add_argument('--object-images',choices=['none','combined_5view'],default='none')
    evaluate=commands.add_parser('evaluate');evaluate.add_argument('dataset',type=Path);evaluate.add_argument('--config',type=Path,required=True);evaluate.add_argument('--output',type=Path,required=True);evaluate.add_argument('--split',default='test');evaluate.add_argument('--repeats',type=int,default=1);evaluate.add_argument('--timeout',type=int,default=180)
    api=commands.add_parser('serve');api.add_argument('--host',default='127.0.0.1');api.add_argument('--port',type=int,default=8765);api.add_argument('--timeout',type=int,default=180)
    args=parser.parse_args()
    if args.command=='request-unity-export':
        target=args.unity_project.resolve()/'.mapping-export-request.json'
        if target.exists():raise ValueError('A Unity export request already exists. Nothing overwritten.')
        if args.max_objects<0:raise ValueError('max-objects cannot be negative')
        target.write_text(json.dumps({'scenePath':args.scene,'outputFolder':str(args.output.resolve()),'imageSize':512,'maxObjects':args.max_objects}),encoding='utf-8')
        print('Request saved:',target);print('Existing AutomaticMappingExport consumes this when Unity is outside Play mode and the scene is saved. No model is run.');return
    store=SemanticStore(args.db)
    try:
        if args.command=='init':print('SQLite initialized without changing existing tables:',args.db);return
        if args.command=='group-archive':
            from semantic_retrieval.grouping import index_archive_groups
            print(json.dumps(index_archive_groups(store,args.scene_id,args.metadata,args.output),indent=2));return
        if args.command=='import-bundle':
            path=import_unity_bundle(args.bundle,args.bundle.parent/'retrieval-manifest.json',interactions=args.interactions)
            print(index_manifest(store,path));print('Next: index',path,'--encode');return
        settings=load(args.settings)
        model_folder=Path(settings.get('clip_model_folder','model'))
        if not model_folder.is_absolute():model_folder=ROOT/model_folder
        needs_encoder=args.command in {'search','serve','evaluate','build-combined'} and not (args.command=='search' and args.retrieval=='metadata_only') or args.command=='index' and args.encode
        encoder=ExistingClipEncoder(model_folder) if needs_encoder else None
        if args.command=='index':print(json.dumps(index_manifest(store,args.manifest,encoder,args.encode),indent=2));return
        if args.command=='build-combined':
            from semantic_retrieval.multiview import build_combined_views
            print(json.dumps(build_combined_views(store,encoder,args.scene_id,args.output,lambda i,n:print(f'Combined images {i}/{n}',flush=True)),indent=2));return
        client=OllamaJSONClient(settings['model'],timeout=args.timeout) if args.command!='search' or args.reranking=='gemma' else None
        service=SemanticSearchService(store,encoder,client,args.audit_root)
        if args.command=='search':
            result=service.search_semantic_objects(args.query,args.scene_id,args.retrieval,args.reranking,args.evidence_mode,args.top_k,
                aggregation=args.aggregation,show_clip_scores=not args.hide_clip_scores,include_images=args.images,enabled_sources=args.sources,group_appearance=args.group_appearance,geometry_evidence=args.geometry_evidence,image_representation=args.image_representation,object_images=args.object_images)
            print(json.dumps(result,indent=2))
        elif args.command=='evaluate':
            from semantic_retrieval.evaluation import evaluate
            print(json.dumps(evaluate(service,load(args.dataset),load(args.config)['configurations'],args.output,args.split,args.repeats),indent=2))
        elif args.command=='serve':
            from semantic_retrieval.http_api import serve
            serve(args.db,encoder,client,args.audit_root,args.host,args.port)
    finally:store.close()


if __name__=='__main__':main()
