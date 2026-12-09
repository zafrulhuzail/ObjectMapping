import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def symmetry(mesh,points,center,axes,config):
    diagonal=np.linalg.norm(mesh.extents)
    def deviation(transformed):
        # Exact closest point on triangles, with spatial acceleration via rtree.
        from trimesh.proximity import closest_point
        distances=closest_point(mesh,transformed)[1]
        d=float(np.mean(distances)/diagonal)
        return {'mean_deviation_diagonal':d,'p95_deviation_diagonal':float(np.quantile(distances,.95)/diagonal),
                'score':float(np.exp(-d/config.symmetry_scale))}
    bilateral=[];rotational=[]
    for i in range(3):
        axis=axes[:,i]
        shifted=points-center
        reflected=points-2*np.outer(shifted@axis,axis)
        bilateral.append({'principal_axis':i,**deviation(reflected)})
        for order in [2,4,8]:
            rotated=shifted@Rotation.from_rotvec(axis*(2*np.pi/order)).as_matrix().T+center
            rotational.append({'principal_axis':i,'rotation_order':order,**deviation(rotated)})
    return {'bilateral':bilateral,'rotational':rotational,'method':'Surface-area samples transformed, then distance to original triangles; score exp(-mean_normalized_distance/scale). Not a proof of exact symmetry.'}


def protrusions(mesh,points,face_indices,center,axes,config):
    coordinates=(points-center)@axes;diag=np.linalg.norm(mesh.extents)
    low,high=np.quantile(coordinates,[config.protrusion_quantile,1-config.protrusion_quantile],axis=0)
    core=high-low;results=[];masks=[]
    adjacency=mesh.face_adjacency
    graph=coo_matrix((np.ones(len(adjacency)*2),(np.r_[adjacency[:,0],adjacency[:,1]],np.r_[adjacency[:,1],adjacency[:,0]])),shape=(len(mesh.faces),len(mesh.faces)))
    _,face_labels=connected_components(graph,directed=False)
    body=(coordinates>=low).all(axis=1)&(coordinates<=high).all(axis=1)
    core_labels=set(face_labels[face_indices[body]])
    for axis in range(3):
        for sign in [-1,1]:
            boundary=high[axis] if sign>0 else low[axis]
            distance=(coordinates[:,axis]-boundary)*sign
            extension=float(distance.max())
            if extension/diag<config.protrusion_extension_fraction:continue
            selected=np.where(distance>extension*.15)[0]
            if len(selected)<config.minimum_protrusion_samples:continue
            # Low sample counts need a larger neighbourhood to avoid reporting
            # random fragments of one broad extremity as thin protrusions.
            radius=max(diag*config.protrusion_cluster_radius,2*np.sqrt(mesh.area/len(points)))
            pairs=list(cKDTree(points[selected]).query_pairs(radius))
            pairs=np.array(pairs,dtype=int).reshape(-1,2)
            graph=coo_matrix((np.ones(len(pairs)*2),(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(len(selected),len(selected)))
            count,labels=connected_components(graph,directed=False)
            for group in range(count):
                indices=selected[labels==group]
                if len(indices)<config.minimum_protrusion_samples:continue
                size=np.ptp(coordinates[indices],axis=0);perp=[i for i in range(3) if i!=axis]
                if any(size[i]>core[i]*config.protrusion_max_perpendicular_fraction for i in perp):continue
                if any(len(set(indices)&set(previous))/min(len(indices),len(previous))>.5 for previous in masks):continue
                masks.append(indices)
                orientation=axes[:,axis]*sign
                same_component=bool(set(face_labels[face_indices[indices]])&core_labels)
                gap=float(cKDTree(points[body]).query(points[indices])[0].min()) if body.any() else None
                results.append({'position_relative_center_diagonal':((points[indices].mean(axis=0)-center)/diag).tolist(),
                    'dimensions_in_principal_frame_m':size.tolist(),'extension_m':float(distance[indices].max()),
                    'extension_diagonal_fraction':float(distance[indices].max()/diag),'orientation':orientation.tolist(),
                    'connection':'same_surface_component_as_core' if same_component else 'separate_or_undetermined_component',
                    'sampled_distance_to_core_m':gap,'sample_count':len(indices),
                    'status':'candidate_only','method':'Thin spatial cluster beyond central projection quantiles; may miss broad/short protrusions or flag shape extremities.'})
    return results,masks


def cavities(mesh,holes,sections,config):
    diag=np.linalg.norm(mesh.extents);eps=diag*1e-6
    if not holes:
        return {'status':'no_section_hole_evidence','candidates':[],
                'limitations':'No observed section hole does not prove absence of cavities; finite slices can miss them.'},[]
    # Stratified selection across axes and section heights, not object-specific.
    holes=sorted(holes,key=lambda h:(h['axis'],h['fraction'],-h['area']))
    chosen=[holes[i] for i in np.unique(np.linspace(0,len(holes)-1,min(len(holes),config.cavity_probe_count)).astype(int))]
    n=42;k=np.arange(n);z=1-2*(k+.5)/n;phi=k*np.pi*(3-np.sqrt(5))
    directions=np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z))
    directions=np.vstack((np.eye(3),-np.eye(3),directions))
    results=[];positions=[]
    for h in chosen:
        point=h['point'];origins=np.repeat(point[None,:],len(directions),axis=0)
        locations,ray_indices,_=mesh.ray.intersects_location(origins,directions,multiple_hits=False)
        hits=np.zeros(len(directions),dtype=bool)
        for position,index in zip(locations,ray_indices):
            if np.linalg.norm(position-point)>eps:hits[index]=True
        blocked=hits[:3];negative=hits[3:6]
        through=[i for i in range(3) if not blocked[i] and not negative[i]]
        open_direction=[{'axis':i,'positive_open':not bool(blocked[i]),'negative_open':not bool(negative[i])} for i in range(3)]
        up=config.up_axis;up_sections=sections['xyz'[up]]['summary']
        depth_fraction=up_sections['sections_with_holes']/max(up_sections['sections'],1)
        if not mesh.is_watertight:
            interpretation='opening_or_mesh_defect_ambiguous'
        elif not blocked[up] and negative[up] and h['axis']==up:
            interpretation='surface_depression_candidate' if depth_fraction<config.shallow_depression_fraction else 'open_top_void_candidate'
        elif through:
            interpretation='through_passage_candidate'
        elif hits.all():
            interpretation='enclosed_void_ray_candidate'
        else:interpretation='externally_accessible_void_candidate'
        results.append({'position_relative_bounds_center':((point-mesh.bounds.mean(axis=0))/diag).tolist(),
            'section_axis':h['axis'],'section_fraction':h['fraction'],'hole_area_m2':h['area'],
            'blocked_ray_fraction':float(hits.mean()),'axis_rays':open_direction,'through_axes':through,
            'interpretation':interpretation,'status':'heuristic_not_proof'})
        positions.append(point)
    return {'status':'section_holes_with_ray_probes','section_hole_samples':len(holes),'candidates':results,
        'limitations':'Finite rays cannot establish sealedness or rule out narrow exits. Closed sections may be tunnels, recesses, handles, or between components. Watertight material can enclose a void open to the exterior.'},positions
