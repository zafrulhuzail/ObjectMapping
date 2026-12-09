from dataclasses import asdict
import time
import numpy as np
from .config import AnalysisConfig
from .mesh import reconstruct,sample_surface,surface_pca,nonmanifold_closed_vertices
from .sections import analyze_sections
from .heuristics import symmetry,protrusions,cavities


def tidy(value):
    if isinstance(value,dict):return {k:tidy(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [tidy(v) for v in value]
    if isinstance(value,np.ndarray):return tidy(value.tolist())
    if isinstance(value,np.generic):return tidy(value.item())
    if isinstance(value,float):return value if np.isfinite(value) else None
    return value


def rounded(value):
    if isinstance(value,dict):return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,list):return [rounded(v) for v in value]
    if isinstance(value,float):return float(f'{value:.4g}')
    return value


def analyze(source,config=None):
    config=config or AnalysisConfig();config.validate();start=time.perf_counter()
    mesh,cleanup,warnings,data=reconstruct(source,config)
    extents=mesh.extents;diagonal=np.linalg.norm(extents);box_volume=float(np.prod(extents))
    components=mesh.split(only_watertight=False,repair=False,engine='scipy')
    edge_counts=np.unique(mesh.edges_sorted,axis=0,return_counts=True)[1]
    boundary=int((edge_counts==1).sum());nonmanifold=int((edge_counts>2).sum())
    watertight=bool(mesh.is_watertight);winding=bool(mesh.is_winding_consistent)
    vertex_bad=nonmanifold_closed_vertices(mesh) if watertight else None
    chi=int(mesh.euler_number);count=len(components)
    genus=count-chi/2 if watertight and winding and nonmanifold==0 and vertex_bad==0 else None
    if genus is not None and (genus<0 or not float(genus).is_integer()):genus=None
    valid_volume=bool(mesh.is_volume and vertex_bad==0)
    volume=float(mesh.volume) if valid_volume else None
    if not valid_volume:warnings.append('Material volume, fill and convexity ratios withheld: mesh is not a positive, watertight, consistently wound volume')
    if not watertight:warnings.append('Non-watertight geometry: an apparent opening may be an intended open surface or a mesh defect')
    if nonmanifold:warnings.append('Non-manifold edges present; genus withheld')
    if vertex_bad:warnings.append('Disconnected/non-circular vertex links present; volume and genus withheld')
    hull=None
    try:hull=float(mesh.convex_hull.volume)
    except Exception as error:warnings.append('Convex hull unavailable: '+type(error).__name__)
    obb=None
    try:
        box=mesh.bounding_box_oriented
        obb={'extents_m':box.primitive.extents.tolist(),'transform_to_analysis_centered_space':box.primitive.transform.tolist(),'volume_m3':float(box.volume)}
    except Exception as error:warnings.append('Oriented bounds unavailable: '+type(error).__name__)
    center,eigenvalues,axes=surface_pca(mesh)
    if any(abs(eigenvalues[i]-eigenvalues[i+1])/max(eigenvalues[0],1e-15)<.02 for i in [0,1]):warnings.append('Similar PCA eigenvalues: corresponding principal directions are not stable or unique')
    normal=mesh.face_normals;areas=mesh.area_faces;alignment=abs(normal[:,config.up_axis]);angle=np.radians(config.normal_angle_degrees)
    horizontal=float(areas[alignment>=np.cos(angle)].sum()/areas.sum());vertical=float(areas[alignment<=np.sin(angle)].sum()/areas.sum())
    dominant=np.argmax(abs(normal),axis=1);bins={}
    for i,name in enumerate('xyz'):
        for sign in [-1,1]:bins[('+' if sign>0 else '-')+name]=float(areas[(dominant==i)&(normal[:,i]*sign>=0)].sum()/areas.sum())
    orientations={'horizontal_ratio':horizontal,'vertical_ratio':vertical,'inclined_ratio':max(0,1-horizontal-vertical),
        'angle_tolerance_degrees':config.normal_angle_degrees,'up_axis':config.up_axis,'signed_dominant_axis_area_fractions':bins,
        'dominant_directions':sorted(bins,key=bins.get,reverse=True)[:3],
        'area_weighted_mean_normal':np.average(normal,axis=0,weights=areas).tolist()}
    sections,section_debug,holes=analyze_sections(mesh,config)
    points,face_indices=sample_surface(mesh,config.sample_count,config.seed)
    symmetry_result=None
    try:symmetry_result=symmetry(mesh,points,center,axes,config)
    except Exception as error:warnings.append('Symmetry unavailable: '+str(error))
    protrusion_result=[];protrusion_masks=[]
    try:protrusion_result,protrusion_masks=protrusions(mesh,points,face_indices,center,axes,config)
    except Exception as error:warnings.append('Protrusion analysis failed; empty candidate list is not evidence of absence: '+str(error))
    cavity_result=None;cavity_points=[]
    try:cavity_result,cavity_points=cavities(mesh,holes,sections,config)
    except Exception as error:warnings.append('Cavity probing unavailable: '+str(error))
    ratios=lambda a,b:float(a/b) if b>1e-15 else None
    measured={'dimensions_m':dict(zip(['width','height','depth'],extents.tolist())),
        'dimensions_cm':dict(zip(['width','height','depth'],(extents*100).tolist())),
        'axis_aligned_bounds_centered_m':mesh.bounds.tolist(),'bounding_box_volume_m3':box_volume,'oriented_bounding_box':obb,
        'proportion_ratios':{'width_height':ratios(extents[0],extents[1]),'width_depth':ratios(extents[0],extents[2]),'height_depth':ratios(extents[1],extents[2])},
        'pca':{'method':'Exact triangle-area surface covariance, not tessellation-weighted vertex PCA','centroid_centered_m':center.tolist(),
            'axes_columns':axes.tolist(),'eigenvalues_m2':eigenvalues.tolist(),'eigenvalue_ratios':[ratios(x,eigenvalues[0]) for x in eigenvalues],
            'elongation':float(np.sqrt(eigenvalues[0]/eigenvalues[1])) if eigenvalues[1]>1e-15 else None,
            'flatness':float(np.sqrt(eigenvalues[2]/eigenvalues[1])) if eigenvalues[1]>1e-15 else None},
        'vertex_count':len(mesh.vertices),'triangle_count':len(mesh.faces),'surface_area_m2':float(mesh.area),'volume_m3':volume,'volume_valid':valid_volume,
        'volume_assumption':'Closed, positive oriented, consistent-winding manifold; self-intersections are not exhaustively tested',
        'bounding_box_fill_ratio':volume/box_volume if valid_volume and box_volume else None,
        'convex_hull_volume_m3':hull,'convexity_ratio':volume/hull if valid_volume and hull else None,
        'connected_components':count,'watertight':watertight,'winding_consistent':winding,'boundary_edges':boundary,'nonmanifold_edges':nonmanifold,
        'euler_characteristic':chi,'nonmanifold_closed_vertices':vertex_bad,'total_surface_genus':int(genus) if genus is not None else None,
        'components':[{'vertices':len(c.vertices),'triangles':len(c.faces),'watertight':bool(c.is_watertight),'signed_volume_m3':float(c.volume) if c.is_watertight and c.is_winding_consistent else None} for c in components],
        'surface_orientation':orientations,'cross_sections':sections,'symmetry':symmetry_result}
    interpreted={'cross_section_profiles':{a:r['summary']['profile'] for a,r in sections.items()},'protrusions':protrusion_result,'cavities':cavity_result}
    full=tidy({'object_id':cleanup['object_id'],'configuration':asdict(config),'mesh_cleanup':cleanup,'measured':measured,'heuristics':interpreted,'analysis_warnings':warnings,'runtime_ms':(time.perf_counter()-start)*1000})
    cavity_counts={}
    if cavity_result:
        for c in cavity_result.get('candidates',[]):cavity_counts[c['interpretation']]=cavity_counts.get(c['interpretation'],0)+1
    compact={'object_id':'Object_001','measured':{'dimensions_cm':(extents*100).tolist(),'surface_area_cm2':mesh.area*10000,
        'volume_cm3':volume*1e6 if valid_volume else None,'volume_valid':valid_volume,'convexity':measured['convexity_ratio'],
        'triangles':len(mesh.faces),'components':count,'watertight':watertight,'boundary_edges':boundary,'nonmanifold_edges':nonmanifold,'genus':measured['total_surface_genus'],
        'pca_ratios':measured['pca']['eigenvalue_ratios'],'horizontal_vertical_inclined_area':[horizontal,vertical,max(0,1-horizontal-vertical)],
        'sections':{a:{'closed':r['summary']['closed_sections'],'slices':r['summary']['sections'],'hole_slices':r['summary']['sections_with_holes'],
            'outer_circularity':r['summary']['median_outer_circularity'],'rectangularity':r['summary']['median_rectangularity'],'taper':r['summary']['tapering_score']} for a,r in sections.items()},
        'bilateral_symmetry_scores':[r['score'] for r in symmetry_result['bilateral']] if symmetry_result else None},
        'heuristics':{'profiles':interpreted['cross_section_profiles'],'protrusion_count':len(protrusion_result),
            'protrusions':[{'relative_position':r['position_relative_center_diagonal'],'size_cm':(np.array(r['dimensions_in_principal_frame_m'])*100).tolist(),'extension_cm':r['extension_m']*100,'connection':r['connection']} for r in protrusion_result[:3]],
            'void_probe_interpretations':cavity_counts},
        'limits':['Dimensions are XYZ in chosen analysis frame; units assume configured Unity scale.','Protrusions, cavities and symmetry interpretations are uncertain; no object identity measured.']}
    if warnings:compact['warnings']=warnings[:3]
    debug={'mesh':mesh,'points':points,'pca_center':center,'pca_axes':axes,'sections':section_debug,'protrusion_masks':protrusion_masks,'cavity_points':cavity_points}
    return full,rounded(tidy(compact)),debug
