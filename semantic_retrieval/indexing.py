"""Explicit stable-ID import/index adapters. Never joins by object names."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from .features import feature,geometry_from_mesh,uv_appearance,spatial_from_bounds


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def resolve_file(root, filename):
    path=(Path(root)/filename).resolve()
    if not path.is_relative_to(Path(root).resolve()) or not path.is_file():
        raise ValueError('Missing file or path escapes export root: '+str(filename))
    return path


def validate_manifest(manifest, root):
    if not manifest.get('scene_id') or manifest.get('id_scope') not in {'stable_unity_global_id','explicit_stable_id'}:
        raise ValueError('Manifest needs a scene ID and explicit stable ID scope')
    seen=set()
    for obj in manifest['objects']:
        oid=obj['object_id']
        if not isinstance(oid,str) or not oid or oid in seen or oid.isdigit():
            raise ValueError('Duplicate, missing or unscoped numeric runtime object ID')
        if manifest['id_scope']=='stable_unity_global_id' and not oid.startswith('GlobalObjectId_V1-'):
            raise ValueError('Expected Unity GlobalObjectId')
        seen.add(oid)
        views=set()
        for image in obj.get('images',[]):
            if not image.get('view_id') or image['view_id'] in views:
                raise ValueError('Duplicate or missing viewpoint ID')
            views.add(image['view_id'])
            path=resolve_file(root,image['path'])
            actual=hashlib.sha256(path.read_bytes()).hexdigest()
            if image.get('sha256') and image['sha256']!=actual:
                raise ValueError('Screenshot SHA-256 mismatch')
        for crop in obj.get('uv_texture_crops',[]):
            resolve_file(root,crop['path'])
    return manifest


def index_manifest(store, manifest_path, encoder=None, encode=False):
    manifest_path=Path(manifest_path).resolve();root=manifest_path.parent
    manifest=validate_manifest(load(manifest_path),root)
    if encode and encoder is None:
        raise ValueError('Explicit encoder required to generate missing embeddings')
    if encoder:
        store.register_model(encoder.model_id,encoder.dimension,encoder.specification)
    existing={(v['scene_id'],v['object_id'],v['view_id']):v for v in store.vectors(encoder.model_id)} if encoder else {}
    count=0;reused=0
    for obj in manifest['objects']:
        oid=obj['object_id'];scene=manifest['scene_id']
        store.put_object(scene,oid,manifest['id_scope'])
        features=copy.deepcopy(obj.get('features',{}))
        raw={'source_manifest':str(manifest_path),'object':obj,'image_role':manifest.get('image_role','Unity object screenshot')}
        if obj.get('retrieval_grouping'):
            raw['retrieval_grouping']=copy.deepcopy(obj['retrieval_grouping'])
        if obj.get('uv_texture_crops'):
            crops=[{**c,'path':str(resolve_file(root,c['path']))} for c in obj['uv_texture_crops']]
            features['appearance'],images=uv_appearance(crops,'manifest:'+hashlib.sha256(manifest_path.read_bytes()).hexdigest())
            raw['approved_appearance_images']=[{'path':path,'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()} for path in images]
        store.put_evidence(scene,oid,features,raw)
        for image in obj.get('images',[]):
            path=resolve_file(root,image['path']);digest=hashlib.sha256(path.read_bytes()).hexdigest()
            previous=existing.get((scene,oid,image['view_id']))
            if previous:
                if previous['image_sha256']!=digest:
                    raise ValueError('Image changed under an existing viewpoint ID. No vector overwritten.')
                reused+=1;continue
            if encode:
                vector=encoder.encode_images([path])[0]
                store.put_embedding(scene,oid,encoder.model_id,image['view_id'],digest,path,vector);count+=1
    return {'scene_id':manifest['scene_id'],'objects':len(manifest['objects']),'new_embeddings':count,'reused_embeddings':reused,
        'model_id':encoder.model_id if encoder else None,'identity_status':'Imported objects remain unknown. No predicted category is promoted.'}


def crop_exported_uv(uv_json, project_root, output, texture_files=None):
    """Reuse the existing UV0 triangle rasterizer for supported shader conventions.

    Each submesh is cropped independently with its own wrap rule. Mirror/mixed
    axes and unknown shader UV conventions are explicitly unavailable.
    """
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/python'))
    from extract_uv_texture import extract
    data=load(uv_json);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    crops=[];limits=[]
    for i,part in enumerate(data.get('submeshes',[])):
        if not part.get('texturePath') or not part.get('baseTextureSelection','').startswith('Known shader convention'):
            limits.append({'slot':part.get('materialIndex'),'reason':'No supported base-colour texture/UV0 convention'});continue
        selected=next((t for t in part.get('textures',[]) if t.get('property')==part.get('textureProperty')),None)
        if selected and (selected.get('wrapU')!=selected.get('wrapV') or selected.get('wrapU') not in {'Repeat','Clamp'}):
            limits.append({'slot':part.get('materialIndex'),'reason':'Mixed/mirrored UV wrapping is not handled by existing cropper'});continue
        if selected is None:
            limits.append({'slot':part.get('materialIndex'),'reason':'Texture wrap evidence missing'});continue
        path=part['texturePath']
        if texture_files is not None:
            if path not in texture_files:
                limits.append({'slot':part.get('materialIndex'),'reason':'Exported texture PNG unavailable'});continue
            path=texture_files[path]
        source=resolve_file(project_root,path)
        clone=copy.deepcopy(data);clone['submeshes']=[copy.deepcopy(part)];clone['submeshes'][0]['texturePath']=str(source.relative_to(Path(project_root).resolve()))
        folder=output/f'submesh-{i}';folder.mkdir(exist_ok=True)
        working=folder/'crop-input.json';working.write_text(json.dumps(clone),encoding='utf-8')
        report=extract(working,Path(project_root),folder,1,'clamp' if selected['wrapU']=='Clamp' else 'repeat')
        for record in report['parts']:
            if record['status']=='Extracted':
                crops.append({'path':str((folder/record['png']).resolve()),'material_index':part['materialIndex'],
                    'evidence_ref':str(Path(uv_json).resolve()),'used_texels':record['uvCoveredPixelCount']})
    return crops,limits


def import_unity_bundle(bundle_path, output_manifest, unity_project=None, interactions=None):
    """Adapter for existing AutomaticMappingExport.bundle.json, no new capture system."""
    bundle_path=Path(bundle_path).resolve();bundle=load(bundle_path);root=bundle_path.parent
    output_manifest=Path(output_manifest).resolve();output_manifest.parent.mkdir(parents=True,exist_ok=True)
    # Keep paths inside one import root. The adapter manifest lives in the bundle folder.
    if output_manifest.parent!=root:
        raise ValueError('Bundle import manifest must be saved beside bundle.json so file references remain scoped')
    meshes={}
    uv_manifest=root/'uv/manifest.json'
    if uv_manifest.exists():
        for part in load(uv_manifest)['objects']:
            meshes[part['globalObjectID']]=resolve_file(root/'uv',part['file'])
    interaction_map={o['object_id']:o for o in load(interactions)['objects']} if interactions else {}
    texture_files={r['assetPath']:r['file'] for r in bundle.get('textures',[])}
    objects=[];geometries={}
    for item in bundle['objects']:
        oid=item['objectID']
        if not oid.startswith('GlobalObjectId_V1-'):raise ValueError('Bundle lacks stable Unity IDs')
        ref=str(bundle_path)+'#'+oid
        geometry={}
        if item.get('size') is not None and item.get('center') is not None:
            size=np.asarray(item['size'],dtype=float);center=np.asarray(item['center'],dtype=float)
            if size.shape!=(3,) or center.shape!=(3,) or not np.isfinite(np.r_[size,center]).all() or (size<0).any():raise ValueError('Invalid Unity bounds')
            geometry={'bounds_m':feature(size.tolist(),'unity_bounds','Exported group renderer world AABB, assuming metres','measured',[ref]),
                'center_m':feature(center.tolist(),'unity_bounds','Exported renderer world AABB center','measured',[ref]),
                'coordinate_space':feature('world','unity_bounds','Exported coordinate frame','measured',[ref]),
                'aspect_ratios':feature((size/max(float(size.max()),1e-12)).tolist(),'unity_bounds','XYZ extents divided by longest extent','derived',[ref]),
                'hollow_interior':feature(None,'unity_bounds','Not inferred from bounding boxes','unavailable',[ref])}
        crops=[];limits=[]
        for mesh_id in item.get('meshIDs',[]):
            if mesh_id not in meshes:continue
            part_crops,part_limits=crop_exported_uv(meshes[mesh_id],root,root/'retrieval-crops'/hashlib.sha256(oid.encode()).hexdigest()[:16]/hashlib.sha256(mesh_id.encode()).hexdigest()[:12],texture_files)
            crops.extend(part_crops);limits.extend(part_limits)
        features={'geometry':geometry,'interactions':interaction_map.get(oid,{})}
        geometries[oid]=geometry
        objects.append({'object_id':oid,'images':[{'view_id':str(i),'path':v['file']} for i,v in enumerate(item['views'])],
            'features':features,'uv_texture_crops':[{**c,'path':str(Path(c['path']).relative_to(root))} for c in crops],
            'raw_unity_item':item,'limitations':limits,'notes':'Material tint absent from bundle texture references. UV statistics use decoded texture pixels without an invented tint.'})
    context=spatial_from_bounds(geometries)
    for obj in objects:obj['features']['context']=context.get(obj['object_id'],{})
    manifest={'scene_id':'scene_'+hashlib.sha256(bundle['scene'].encode()).hexdigest()[:20], 'id_scope':'stable_unity_global_id',
        'image_role':'Five isolated rendered-object screenshots from AutomaticMappingExport','objects':objects,'raw_scene_path':bundle['scene']}
    output_manifest.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return output_manifest
