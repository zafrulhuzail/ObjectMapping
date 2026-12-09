"""Allowlisted numeric evidence and anonymous state transitions for reranking.

Original names, paths, method/class names and arbitrary descriptions are never
copied into a model package. Original evidence remains in SQLite for auditing.
"""
import hashlib
import json
import re
from pathlib import Path

MODES={'A':(), 'B':('geometry',), 'C':('geometry','appearance'),
       'D':('geometry','appearance','context'), 'E':('geometry','appearance','context','interactions')}
MODE_NAMES={'clip_only':'A','geometry':'B','geometry_uv':'C','geometry_uv_context':'D','geometry_uv_context_interactions':'E'}
ALLOWED={
    'geometry':{'bounds_m','center_m','aspect_ratios','vertex_count','hollow_interior','volume_m3','coordinate_space','analysis_measured','analysis_heuristics','analysis_warning_count'},
    'appearance':{'dominant_colors','color_spread','material_tints'},
    'context':{'neighbours','grounded'},
}
SOURCES={'mesh_geometry','unity_bounds','uv_texture','scene_bounds','material_tint','geometry_analysis'}
STATUSES={'measured','derived','unavailable','heuristic'}
DETAILED_GEOMETRY={'analysis_measured','analysis_heuristics','analysis_warning_count'}


def geometry_fields(geometry, profile):
    if profile not in {'basic','detailed','all'}:raise ValueError('Unknown geometry evidence profile')
    return {k:v for k,v in geometry.items() if profile=='all' or
            (k in DETAILED_GEOMETRY if profile=='detailed' else k not in DETAILED_GEOMETRY)}


def opaque_id(scene_id, object_id):
    return 'O_'+hashlib.sha256((scene_id+'\0'+object_id).encode()).hexdigest()[:20]


def numeric_value(value):
    if isinstance(value,float):
        return round(value,6)
    if value is None or isinstance(value,(bool,int)):
        return value
    if isinstance(value,list):
        return [numeric_value(v) for v in value]
    if isinstance(value,dict):
        allowed={'rgb_0_1','fraction_of_used_texels','aabb_gap_m','relative_center_m'}
        return {k:numeric_value(v) for k,v in value.items() if k in allowed}
    raise ValueError('Non-numeric descriptive metadata is not allowed in anonymous measured fields')


def analysis_value(name, raw):
    """Only known module measurements and structural enums reach the model.

    Original IDs, input paths, names, arbitrary descriptions and module-generated
    semantic labels are not forwarded. Full analysis stays in private evidence.
    """
    if raw is None:return None
    def numbers(value):
        if isinstance(value,dict):raise ValueError('Unexpected named structure in a numeric analysis field')
        if isinstance(value,list):return [numbers(v) for v in value]
        return numeric_value(value)
    if name=='analysis_measured':
        fields={'dimensions_cm','surface_area_cm2','volume_cm3','volume_valid','convexity','triangles','components','watertight','boundary_edges','nonmanifold_edges','genus','pca_ratios','horizontal_vertical_inclined_area','bilateral_symmetry_scores'}
        value={k:numbers(v) for k,v in raw.items() if k in fields}
        section_fields={'closed','slices','hole_slices','outer_circularity','rectangularity','taper'}
        value['sections']={axis:{k:numbers(v) for k,v in record.items() if k in section_fields}
                           for axis,record in raw.get('sections',{}).items() if axis in {'x','y','z'}}
        return value
    profiles={'approximately_circular','approximately_rectangular','irregular_or_mixed','unknown'}
    connections={'same_surface_component_as_core','separate_or_undetermined_component'}
    voids={'opening_or_mesh_defect_ambiguous','surface_depression_candidate','open_top_void_candidate','through_passage_candidate','enclosed_void_ray_candidate','externally_accessible_void_candidate'}
    value={'profiles':{axis:p for axis,p in raw.get('profiles',{}).items() if axis in {'x','y','z'} and p in profiles},
           'protrusion_count':numbers(raw.get('protrusion_count')),
           'void_probe_interpretations':{k:numbers(v) for k,v in raw.get('void_probe_interpretations',{}).items() if k in voids},
           'protrusions':[]}
    for protrusion in raw.get('protrusions',[])[:3]:
        row={k:numbers(v) for k,v in protrusion.items() if k in {'relative_position','size_cm','extension_cm'}}
        if protrusion.get('connection') in connections:row['connection']=protrusion['connection']
        value['protrusions'].append(row)
    return value


def behavior_summary(value, refs, reference, object_aliases=None, scene_id=None):
    """Retain behavior expressions while anonymizing every revealing identifier.

    Method/class names and feedback literals are deliberately withheld, unlike
    earlier prompt-generation experiments. No state expression is evaluated.
    """
    result=[]
    identifiers={}
    def expression(text):
        if not isinstance(text,str) or len(text)>1200 or '"' in text or "'" in text:
            return None
        def substitute(match):
            token=match.group()
            if token in {'true','false','null','this','Input','GetKeyDown','GetKey','KeyCode','E','Q','R','Time','deltaTime','SetActive'}:
                return token
            if token not in identifiers:
                identifiers[token]='V'+str(len(identifiers)+1)
            return identifiers[token]
        return re.sub(r'\b[A-Za-z_]\w*\b',substitute,text)
    actions=value.get('supported_interactions',[])+value.get('possible_interactions',[])
    for i,action in enumerate(actions[:4],1):
        key=reference({'section':'interactions','source':action.get('evidence',{}),'interaction_id':action.get('interaction_id')})
        paths=[]
        for path in action.get('execution_paths',[])[:4]:
            conditions=[expression(c) for c in path.get('preconditions',[])]
            effects=[]
            for effect in path.get('immediate_effects',[])[:8]:
                if 'field' in effect:
                    raw=effect['field']+' '+effect.get('operation','=')+' '+effect.get('expression',str(effect.get('value')))
                else:
                    # Preserve a known operation contract, never arbitrary method names.
                    call=effect.get('call','')
                    raw=call if '.SetActive(' in call else ''
                anonymized=expression(raw)
                if anonymized:
                    effects.append(anonymized)
            paths.append({'conditions':[c for c in conditions if c is not None],'state_changes':effects})
        if paths:
            related=[]
            for dependency in action.get('object_dependencies',[]):
                alias=(object_aliases or {}).get((scene_id,dependency.get('object_id')))
                if alias and alias not in related:related.append(alias)
            continuations=[]
            for continuation in action.get('delayed_effects',[])[:2]:
                events=[]
                for effect in continuation.get('effects',[])[:8]:
                    code=expression(effect.get('code',''))
                    if code:
                        events.append({'conditions':[c for c in (expression(c) for c in effect.get('conditions',[])) if c is not None],'effect':code})
                if events:
                    common=[condition for condition in events[0]['conditions'] if all(condition in e['conditions'] for e in events)]
                    for event in events:event['conditions']=[c for c in event['conditions'] if c not in common]
                    ref=reference({'section':'interactions','role':'possible_continuation','evidence':continuation})
                    continuations.append({'status':'possible_state_continuation','base_conditions':common,'events':events,'evidence_refs':[ref]})
            result.append({'behavior_id':'M'+str(i),'association_status': 'static_reference_supported' if action in value.get('supported_interactions',[]) else 'static_candidate',
                'execution_paths':paths,'availability_now':'unknown','runtime_verified':False,'evidence_refs':[key],
                'variable_scope':'this object only','related_state_reference_object_ids':related,
                'possible_continuations':continuations,
                })
    return result


def build_evidence(store, candidates, mode='D', show_clip_scores=True, include_images=False, enabled_sources=None,geometry_evidence='all',object_images='none'):
    if object_images not in {'none','combined_5view'}:raise ValueError('Unknown object image source')
    mode=MODE_NAMES.get(mode,mode)
    if mode not in MODES:
        raise ValueError('Evidence mode must be A, B, C, D or E')
    sections=MODES[mode] if enabled_sources is None else tuple(enabled_sources)
    if len(set(sections))!=len(sections) or not set(sections)<={'geometry','appearance','context','interactions'}:
        raise ValueError('Invalid/duplicate independent evidence sources')
    if mode=='A' and sections:raise ValueError('Mode A is CLIP only')
    refs={};identity_map={};packages=[];images=[]
    # Input order cannot reveal CLIP rank when scores are hidden.
    ordered=sorted(candidates,key=lambda c:opaque_id(c['scene_id'],c['object_id']))
    aliases={(c['scene_id'],c['object_id']):'C'+str(i+1).zfill(3) for i,c in enumerate(ordered)}
    others=sorted((o for o in store.objects() if (o['scene_id'],o['object_id']) not in aliases),key=lambda o:opaque_id(o['scene_id'],o['object_id']))
    neighbour_aliases={**aliases,**{(o['scene_id'],o['object_id']):'N'+str(i+1).zfill(3) for i,o in enumerate(others)}}
    for candidate in ordered:
        scene,oid=candidate['scene_id'],candidate['object_id']
        alias=aliases[(scene,oid)];identity_map[alias]={'scene_id':scene,'object_id':oid}
        stored=store.evidence(scene,oid)
        features=stored['features']
        package={'object_id':alias,'evidence':{}}
        def reference(value):
            key='E'+str(len(refs)+1).zfill(3)
            refs[key]={'object_id':alias,'original_evidence':value,'snapshot_hash':stored['evidence_hash']}
            return key
        if show_clip_scores and 'clip_similarity' in candidate:
            key=reference({'source':'clip','rank':candidate['clip_rank'],'similarity':candidate['clip_similarity']})
            package['clip']={'similarity':candidate['clip_similarity'],'rank':candidate['clip_rank'],'evidence_refs':[key]}
        for section in sections:
            if section=='interactions':
                behavior=behavior_summary(features.get(section,{}),refs,reference,neighbour_aliases,scene)
                if behavior:package['evidence'][section]=behavior
                continue
            values={}
            missing=[];source_kinds=set()
            section_features=features.get(section,{})
            if section=='geometry':section_features=geometry_fields(section_features,geometry_evidence)
            for name in sorted(ALLOWED[section]):
                feature=section_features.get(name)
                if not isinstance(feature,dict) or feature.get('source') not in SOURCES or feature.get('status') not in STATUSES:
                    continue
                raw=feature.get('value')
                if name=='coordinate_space':
                    if raw not in {'world','local'}:continue
                    value=raw
                elif name in {'analysis_measured','analysis_heuristics'}:
                    try:value=analysis_value(name,raw)
                    except (ValueError,TypeError,AttributeError):continue
                elif name=='neighbours':
                    value=[]
                    for neighbour in raw or []:
                        target=(scene,neighbour.get('object_id'))
                        # Out-of-candidate neighbours remain opaque. No accepted/predicted label is exposed.
                        neighbour_alias=neighbour_aliases.get(target)
                        if neighbour_alias:
                            value.append({'object_id':neighbour_alias,**numeric_value(neighbour)})
                else:
                    try:value=numeric_value(raw)
                    except ValueError:continue
                key=reference({'section':section,'field':name,'feature':feature})
                source_kinds.add(feature['source'])
                if feature['status']=='unavailable':
                    missing.append({'field':name,'evidence_refs':[key]})
                else:
                    values[name]={'value':value,'status':feature['status'],'evidence_refs':[key]}
            if values or missing:
                values['_source_kinds']=sorted(source_kinds)
                if missing:values['_unavailable']=missing
                package['evidence'][section]=values
            if section=='geometry' and geometry_evidence=='detailed':
                value=package['evidence'].setdefault('geometry',{})
                record=stored['raw'].get('detailed_geometry_analysis',{})
                if record.get('status')=='complete' and record.get('analysis_space') in {'local','world'}:
                    ref=reference({'section':'geometry','field':'detailed_analysis_frame','analysis_space':record['analysis_space']})
                    value['analysis_frame']={'value':record['analysis_space'],'evidence_refs':[ref]}
                if not any(k in value for k in DETAILED_GEOMETRY) and '_unavailable' not in value:
                    value['_unavailable']=[{'field':'detailed_geometry_analysis'}]
        packages.append(package)
        if include_images and 'appearance' in sections:
            for image in stored['raw'].get('approved_appearance_images',[])[:2]:
                if not isinstance(image,dict) or not image.get('sha256'):
                    raise ValueError('Appearance images require stored provenance hashes')
                path=image['path']
                if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=image['sha256']:
                    raise ValueError('Appearance image changed after evidence indexing')
                ref=reference({'source':'uv_masked_texture','file':path,'sha256':image['sha256']})
                images.append({'object_id':alias,'evidence_ref':ref,'path':path,'sha256':image['sha256'],'kind':'uv_texture'})
        if object_images=='combined_5view':
            descriptor=stored['raw'].get('combined_object_image',{})
            if not descriptor.get('path') or not descriptor.get('sha256'):raise ValueError('Combined object image missing. Build combined views first.')
            path=descriptor['path']
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=descriptor['sha256']:raise ValueError('Combined object image changed after indexing')
            ref=reference({'source':'combined_object_views','file':path,'sha256':descriptor['sha256'],'source_views':descriptor.get('source_views',[])})
            images.append({'object_id':alias,'evidence_ref':ref,'path':path,'sha256':descriptor['sha256'],'kind':'combined_object_views'})
    # Only IDs enter the model prompt, never local file paths or original reference text.
    public={'candidates':packages,'evidence_mode':mode,'clip_scores_visible':show_clip_scores,
        'geometry_evidence':geometry_evidence,'object_images':object_images,
        'enabled_sources':list(sections),
        'numeric_projection':'Model-facing measurements rounded to 6 decimal places; originals retained in audit.',
        'limits':['AABB proportions do not establish hollowness or category.','Detailed geometry analysis uses cleaned triangles and the recorded local/world frame. Sections are sampled on X/Y/Z, with Y treated as up. Structural profiles, symmetry, voids and protrusions are heuristic, not verified anatomy. Zero detected protrusions does not prove a handle or extension is absent. Hole slices do not by themselves prove an opening. Invalid volume is withheld.','UV colour statistics describe used texels, not surface-area-weighted or final shaded appearance.','Static interactions have opaque identifiers, are not verified and may be partial. Physical meanings of state variables are unknown.','No neighbouring object identity is assumed.']}
    if images:
        textures=[im for im in images if im['kind']=='uv_texture']
        objects=[im for im in images if im['kind']=='combined_object_views']
        if textures:public['appearance_images']=[{'object_id':im['object_id'],'evidence_ref':im['evidence_ref'],'role':'UV-masked base-colour texture, not an object rendering'} for im in textures]
        if objects:public['object_view_images']=[{'object_id':im['object_id'],'evidence_ref':im['evidence_ref'],'role':'Five views of ONE object, arranged left to right then top to bottom. Same object in every panel, not five instances. Sixth panel is blank.'} for im in objects]
        public['image_input_order']=[{'image_number':i,'object_id':im['object_id'],'kind':im['kind'],'evidence_ref':im['evidence_ref']} for i,im in enumerate(images,1)]
    # Ensure no invalid floating-point literal can be serialized into an inference request.
    json.dumps(public,allow_nan=False)
    return public, {'identity_map':identity_map,'evidence_references':refs,'images':images}
