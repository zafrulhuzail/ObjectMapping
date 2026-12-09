"""Measured/derived evidence adapters. No identity prediction or name matching."""
from pathlib import Path
import numpy as np
from PIL import Image


def feature(value, source, derivation_method, status, refs):
    return {'value':value,'source':source,'derivation_method':derivation_method,'status':status,'evidence_refs':list(refs)}


def geometry_from_mesh(data, source_ref):
    vertices=data.get('vertices',[])
    if not vertices:
        return {'availability':feature(None,'mesh_geometry','No vertex positions supplied','unavailable',[source_ref])}
    v=np.asarray([[p['x'],p['y'],p['z']] if isinstance(p,dict) else p for p in vertices],dtype=float)
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all():
        raise ValueError('Invalid mesh positions')
    matrix=data.get('localToWorldMatrix',data.get('local_to_world'))
    if matrix is not None:
        if isinstance(matrix,dict):
            prefix='e' if 'e00' in matrix else 'm'
            matrix=[[matrix[f'{prefix}{i}{j}'] for j in range(4)] for i in range(4)]
        matrix=np.asarray(matrix,dtype=float)
        if matrix.shape!=(4,4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3],[0,0,0,1]):
            raise ValueError('Invalid mesh transformation')
        v=(np.c_[v,np.ones(len(v))]@matrix.T)[:,:3]
        space='world AABB after full exported transform'
    else:
        space='mesh-local AABB. World scale unavailable'
    size=np.ptp(v,axis=0)
    result={'bounds_m':feature(size.tolist(),'mesh_geometry',space+' assuming 1 Unity unit = 1 metre','derived',[source_ref]),
        'coordinate_space':feature('world' if matrix is not None else 'local','mesh_geometry','Export transform presence','measured',[source_ref]),
        'center_m':feature(((v.min(axis=0)+v.max(axis=0))/2).tolist(),'mesh_geometry',space,'derived',[source_ref]),
        'aspect_ratios':feature((size/max(float(size.max()),1e-12)).tolist(),'mesh_geometry','XYZ extents divided by longest extent','derived',[source_ref]),
        'vertex_count':feature(len(v),'mesh_geometry','Exported vertex count','measured',[source_ref]),
        'hollow_interior':feature(None,'mesh_geometry','No reliable opening test performed','unavailable',[source_ref]),
        'volume_m3':feature(None,'mesh_geometry','AABB volume is not object material volume','unavailable',[source_ref])}
    return result


def uv_appearance(crops, source_ref):
    """Use alpha coverage as a pixel mask, never the RGB hidden outside UVs.

    Statistics describe used texels, not visible mesh surface-area weighting.
    Material tint multiplication is a documented sRGB approximation.
    """
    samples=[];weights=[];refs=[];images=[]
    for record in crops:
        path=Path(record['path'])
        with Image.open(path) as image:
            rgba=np.asarray(image.convert('RGBA'),dtype=np.float64)/255
        mask=rgba[:,:,3]>0
        if not mask.any():
            continue
        rgb=rgba[:,:,:3][mask]
        tint=record.get('tint')
        if tint is not None:
            tint=[tint[k] for k in ('r','g','b')] if isinstance(tint,dict) else tint[:3]
            rgb=np.clip(rgb*np.asarray(tint,dtype=float),0,1)
        samples.append(rgb);weights.extend(rgba[:,:,3][mask].tolist())
        refs.append(record.get('evidence_ref',source_ref));images.append(str(path.resolve()))
    if not samples:
        return {'availability':feature(None,'uv_texture','No usable UV-masked base-colour texture pixels','unavailable',[source_ref])},[]
    values=np.vstack(samples);weight=np.asarray(weights)
    quantized=np.minimum((values*4).astype(int),3)
    keys,indices=np.unique(quantized,axis=0,return_inverse=True)
    mass=np.bincount(indices,weights=weight)
    bins=[]
    for i in np.argsort(-mass)[:5]:
        member=indices==i
        bins.append({'rgb_0_1':np.round(np.average(values[member],axis=0,weights=weight[member]),4).tolist(),
            'fraction_of_used_texels':round(float(mass[i]/mass.sum()),5)})
    return {'dominant_colors':feature(bins,'uv_texture','UV-mask alpha-weighted used-texel 4-bin/channel histogram; optional tint multiplication in decoded sRGB, not shader output','derived',refs),
        'color_spread':feature(np.round(values.std(axis=0),4).tolist(),'uv_texture','Standard deviation of used texels, not a semantic surface pattern','derived',refs),
        'limitations':feature(['Not mesh-surface-area weighted','Lighting/custom shader/procedural effects unavailable','No semantic pattern or category inferred'], 'uv_texture','Explicit sampling limits','limitation',refs)},images


def spatial_from_bounds(rows, max_neighbours=3):
    """Geometric neighbours only, no guessed floor or neighbour identities."""
    result={}
    for oid,geometry in rows.items():
        if 'center_m' not in geometry or 'bounds_m' not in geometry or geometry.get('coordinate_space',{}).get('value')!='world':
            continue
        center=np.asarray(geometry['center_m']['value']);size=np.asarray(geometry['bounds_m']['value'])
        neighbours=[]
        for other,g in rows.items():
            if other==oid or 'center_m' not in g or 'bounds_m' not in g or g.get('coordinate_space',{}).get('value')!='world':
                continue
            delta=np.asarray(g['center_m']['value'])-center
            distance=float(np.linalg.norm(np.maximum(np.abs(delta)-(size+np.asarray(g['bounds_m']['value']))/2,0)))
            neighbours.append({'object_id':other,'aabb_gap_m':round(distance,5),'relative_center_m':delta.tolist()})
        neighbours.sort(key=lambda n:(n['aabb_gap_m'],n['object_id']))
        refs=geometry['center_m']['evidence_refs']+geometry['bounds_m']['evidence_refs']
        result[oid]={'neighbours':feature(neighbours[:max_neighbours],'scene_bounds','Nearest world-axis-aligned bounding boxes within the supplied object set, not physical surface contact or semantic relations','derived',refs),
            'grounded':feature(None,'scene_bounds','No independently established supporting surface','unavailable',refs)}
    return result
