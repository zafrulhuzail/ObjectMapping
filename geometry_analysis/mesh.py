import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import trimesh


def vectors(values):
    if len(values)>0 and isinstance(values[0],dict):
        return np.array([[v['x'],v['y'],v['z']] for v in values],dtype=float)
    return np.asarray(values,dtype=float)


def matrix(value):
    if isinstance(value,dict):
        prefix='e' if 'e00' in value else 'm'
        result=np.array([[value[f'{prefix}{i}{j}'] for j in range(4)] for i in range(4)],dtype=float)
    else:
        result=np.asarray(value,dtype=float)
    if result.shape!=(4,4) or not np.isfinite(result).all() or not np.allclose(result[3],[0,0,0,1]):
        raise ValueError('Expected a finite affine 4x4 Unity transformation matrix')
    return result


def reconstruct(source,config):
    data=json.loads(Path(source).read_text(encoding='utf-8-sig')) if not isinstance(source,dict) else source
    payload=data.get('mesh',data)
    obj=data.get('object',data)
    vertices=vectors(payload.get('vertices',[]))
    if vertices.ndim!=2 or vertices.shape[1]!=3 or len(vertices)<3:
        raise ValueError('Mesh needs at least three 3D vertices')
    warnings=[];faces=[];invalid=0;unsupported=0
    for part in payload.get('submeshes',[]):
        if part.get('topology')!='Triangles':unsupported+=1;continue
        indices=np.asarray(part.get('indices',[]))
        if indices.ndim!=1:raise ValueError('Triangle indices must be a flat list')
        if len(indices)%3:warnings.append('Incomplete trailing triangle indices discarded')
        for face in indices[:len(indices)//3*3].reshape(-1,3):
            if not np.isfinite(face.astype(float)).all() or not np.equal(face,np.floor(face.astype(float))).all() or min(face)<0 or max(face)>=len(vertices):invalid+=1;continue
            face=face.astype(int)
            if not np.isfinite(vertices[face]).all():invalid+=1;continue
            faces.append(face)
    if not faces:raise ValueError('No valid triangles')
    faces=np.asarray(faces,dtype=int)
    source_vertex_count=len(vertices);source_face_count=len(faces)+invalid
    finite=np.isfinite(vertices).all(axis=1)
    old_to_new=np.full(len(vertices),-1,dtype=int);old_to_new[finite]=np.arange(finite.sum())
    vertices=vertices[finite];faces=old_to_new[faces]
    referenced=np.unique(faces)
    remap=np.full(len(vertices),-1,dtype=int);remap[referenced]=np.arange(len(referenced))
    vertices=vertices[referenced];faces=remap[faces]
    referenced_count=len(vertices)
    coordinate_space=payload.get('coordinate_space','mesh local coordinates').lower()
    already_world='world' in coordinate_space
    transform=np.eye(4);transform_note='Local coordinates retained without object scale'
    if config.space=='world' and not already_world:
        value=obj.get('local_to_world')
        if value is not None:
            transform=matrix(value);transform_note='Full local_to_world applied once; separate scale/rotation/position NOT reapplied'
        else:
            from scipy.spatial.transform import Rotation
            scale=obj.get('scale',{'x':1,'y':1,'z':1})
            scale=np.array([scale[a] for a in ['x','y','z']]) if isinstance(scale,dict) else np.array(scale)
            rotation=obj.get('rotation_quaternion',obj.get('rotation',{'x':0,'y':0,'z':0,'w':1}))
            q=[rotation[a] for a in ['x','y','z','w']] if isinstance(rotation,dict) else rotation
            transform[:3,:3]=Rotation.from_quat(q).as_matrix()@np.diag(scale)
            position=obj.get('position',{'x':0,'y':0,'z':0})
            transform[:3,3]=[position[a] for a in ['x','y','z']] if isinstance(position,dict) else position
            transform_note='TRS composed once because local_to_world was absent'
        vertices=trimesh.transform_points(vertices,transform)
        if np.linalg.det(transform[:3,:3])<0:
            faces=faces[:,::-1];warnings.append('Triangle winding reversed to account for mirrored transformation')
    elif already_world:
        if config.space=='local':raise ValueError('Cannot request local geometry from world vertices without an explicit inverse transform convention')
        transform_note='Input declares world coordinates; local_to_world and scale not reapplied'
    vertices=vertices*config.units_to_meters
    if not np.isfinite(vertices).all():raise ValueError('Transformation produced nonfinite vertices')
    # Center before numerical analysis; retain the actual transformed center separately.
    center=vertices.mean(axis=0);vertices-=center
    diagonal=float(np.linalg.norm(np.ptp(vertices,axis=0)))
    if diagonal<=0:raise ValueError('Mesh has zero spatial extent')
    unique,inverse=np.unique(vertices,axis=0,return_inverse=True)
    exact_unique_count=len(unique)
    parent=np.arange(len(unique))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for a,b in sorted(cKDTree(unique).query_pairs(diagonal*config.weld_relative_tolerance)):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    roots=np.array([find(i) for i in range(len(unique))]);_,newinverse=np.unique(roots,return_inverse=True)
    welded=unique[np.unique(roots)];faces=newinverse[inverse[faces]]
    cross=np.cross(welded[faces[:,1]]-welded[faces[:,0]],welded[faces[:,2]]-welded[faces[:,0]])
    valid=np.linalg.norm(cross,axis=1)>diagonal**2*1e-14
    degenerate=int((~valid).sum());faces=faces[valid]
    if not len(faces):raise ValueError('All triangles are degenerate')
    _,indices=np.unique(np.sort(faces,axis=1),axis=0,return_index=True)
    duplicate_faces=len(faces)-len(indices);faces=faces[np.sort(indices)]
    mesh=trimesh.Trimesh(vertices=welded,faces=faces,process=False)
    mesh.remove_unreferenced_vertices()
    if invalid:warnings.append(f'{invalid} invalid triangles discarded')
    if degenerate:warnings.append(f'{degenerate} zero/near-zero area triangles discarded')
    if duplicate_faces:warnings.append(f'{duplicate_faces} coincident triangles discarded; original sidedness may be lost')
    if unsupported:warnings.append(f'{unsupported} non-triangle submeshes skipped')
    info={'source_vertex_count':source_vertex_count,'referenced_vertex_count':referenced_count,'exact_unique_vertex_count':exact_unique_count,'source_triangle_count':source_face_count,
        'welded_vertex_count':len(mesh.vertices),'triangle_count':len(mesh.faces),'invalid_triangles_removed':invalid,
        'degenerate_triangles_removed':degenerate,'duplicate_triangles_removed':duplicate_faces,
        'weld_tolerance_m':diagonal*config.weld_relative_tolerance,'transformation':transform_note,
        'analysis_space':config.space,'units_to_meters':config.units_to_meters,'coordinate_center_world_m':center.tolist(),
        'object_id':str(obj.get('runtime_object_id',obj.get('id','Object_001')))}
    return mesh,info,warnings,data


def sample_surface(mesh,count,seed):
    rng=np.random.default_rng(seed)
    faces=rng.choice(len(mesh.faces),size=count,p=mesh.area_faces/mesh.area)
    r=rng.random((count,2));a=np.sqrt(r[:,0]);b=r[:,1]
    weights=np.column_stack((1-a,a*(1-b),a*b))
    points=np.einsum('ni,nij->nj',weights,mesh.triangles[faces])
    return points,faces


def surface_pca(mesh):
    areas=mesh.area_faces;triangles=mesh.triangles
    center=np.average(triangles.mean(axis=1),axis=0,weights=areas)
    t=triangles-center;s=t.sum(axis=1)
    moments=(np.einsum('nki,nkj->nij',t,t)+np.einsum('ni,nj->nij',s,s))/12
    cov=np.einsum('n,nij->ij',areas,moments)/areas.sum()
    values,axes=np.linalg.eigh(cov);order=np.argsort(-values);values=np.maximum(values[order],0);axes=axes[:,order]
    for i in range(3):
        if axes[np.argmax(abs(axes[:,i])),i]<0:axes[:,i]*=-1
    if np.linalg.det(axes)<0:axes[:,-1]*=-1
    return center,values,axes


def nonmanifold_closed_vertices(mesh):
    """A closed manifold vertex must have one connected circular face fan."""
    fans=[{} for _ in mesh.vertices]
    for face_id,face in enumerate(mesh.faces):
        for vertex in face:fans[vertex][face_id]=set()
    for (a,b),edge in zip(mesh.face_adjacency,mesh.face_adjacency_edges):
        for vertex in edge:
            fans[vertex][a].add(b);fans[vertex][b].add(a)
    bad=0
    for fan in fans:
        if not fan:continue
        seen=set();stack=[next(iter(fan))]
        while stack:
            face=stack.pop()
            if face in seen:continue
            seen.add(face);stack.extend(fan[face]-seen)
        if len(seen)!=len(fan) or any(len(v)!=2 for v in fan.values()):bad+=1
    return bad
