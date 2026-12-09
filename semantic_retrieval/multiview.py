"""Deterministic contact sheets: five existing views, no generated image content."""
import copy
import hashlib
import json
from pathlib import Path
import uuid
from PIL import Image

PROFILE='five-views-square-3x2-v1'
REPRESENTATION='combined_5view'
SIZE=768
BACKGROUND=(45,48,54)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_sheet(paths,output):
    if len(paths)!=5:raise ValueError('Combined five-view image requires exactly five source screenshots')
    canvas=Image.new('RGB',(SIZE,SIZE),BACKGROUND)
    tile=SIZE//3
    # Square canvas prevents CLIP's center crop discarding outer panels.
    for i,path in enumerate(paths):
        with Image.open(path) as original:
            rgba=original.convert('RGBA')
            background=Image.new('RGBA',rgba.size,BACKGROUND+(255,))
            image=Image.alpha_composite(background,rgba).convert('RGB')
            image.thumbnail((tile,tile),Image.Resampling.LANCZOS)
        x=(i%3)*tile+(tile-image.width)//2
        y=tile//2+(i//3)*tile+(tile-image.height)//2
        canvas.paste(image,(x,y))
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_name(output.stem+'-'+uuid.uuid4().hex+'.tmp.png')
    canvas.save(temporary,format='PNG');temporary.replace(output)
    return output


def build_combined_views(store,encoder,scene_id=None,output=None,progress=None):
    store.register_model(encoder.model_id,encoder.dimension,encoder.specification)
    if output is None:
        if store.path==':memory:':raise ValueError('Output folder required for an in-memory database')
        output=Path(store.path).resolve().parent/'combined-views'
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    by_object={}
    for row in store.vectors(encoder.model_id,scene_id,representation='individual'):
        by_object.setdefault((row['scene_id'],row['object_id']),[]).append(row)
    existing={(r['scene_id'],r['object_id'],r['view_id']):r for r in store.vectors(encoder.model_id,scene_id,representation=REPRESENTATION)}
    summary={'profile':PROFILE,'created':0,'reused':0,'unavailable':[], 'objects':len(store.objects(scene_id))}
    objects=store.objects(scene_id)
    for index,obj in enumerate(objects,1):
        scene,oid=obj['scene_id'],obj['object_id'];sources=by_object.get((scene,oid),[])
        if len(sources)!=5:
            summary['unavailable'].append({'scene_id':scene,'object_id':oid,'reason':f'Expected five individual views, found {len(sources)}'})
            if progress:progress(index,len(objects))
            continue
        manifest={'profile':PROFILE,'source_views':[{'view_id':r['view_id'],'sha256':r['image_sha256']} for r in sources],
                  'canvas':[SIZE,SIZE],'layout':'Three columns, two rows, centered vertically. First five slots in row-major order. Sixth slot blank.',
                  'background_rgb':list(BACKGROUND),'labels_on_image':False}
        digest=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        view_id=PROFILE+':'+digest[:20]
        directory=output/hashlib.sha256((scene+'\0'+oid).encode()).hexdigest()[:20]
        path=directory/(digest[:20]+'.png')
        old=existing.get((scene,oid,view_id))
        for source in sources:
            if sha(source['image_path'])!=source['image_sha256']:raise ValueError('Source screenshot changed: '+source['view_id'])
        if old:
            path=Path(old['image_path'])
            if not path.is_file() or sha(path)!=old['image_sha256']:raise ValueError('Saved combined image is missing or changed. Rebuild this explicit revision before use.')
            image_sha=old['image_sha256'];summary['reused']+=1
        else:
            make_sheet([r['image_path'] for r in sources],path)
            image_sha=sha(path);vector=encoder.encode_images([path])[0]
            store.put_embedding(scene,oid,encoder.model_id,view_id,image_sha,path,vector,representation=REPRESENTATION,provenance=manifest)
            summary['created']+=1
        saved=store.evidence(scene,oid);raw=copy.deepcopy(saved['raw'])
        raw['combined_object_image']={'path':str(path),'sha256':image_sha,'view_id':view_id,
                                      'model_id':encoder.model_id,'representation':REPRESENTATION,**manifest}
        store.put_evidence(scene,oid,saved['features'],raw)
        if progress:progress(index,len(objects))
    (output/'build-summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary
