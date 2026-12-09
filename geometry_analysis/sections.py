import numpy as np
import trimesh
from shapely.geometry import LineString,Polygon,GeometryCollection
from shapely.ops import polygonize_full,unary_union


def analyze_sections(mesh,config):
    diagonal=np.linalg.norm(mesh.extents);tolerance=diagonal*1e-6
    records={};debug={};hole_points=[]
    for axis,name in enumerate(['x','y','z']):
        normal=np.eye(3)[axis];plane_axes=[i for i in range(3) if i!=axis]
        lo,hi=mesh.bounds[:,axis];rows=[];plots=[]
        for fraction in (np.arange(config.section_count)+.5)/config.section_count:
            offset=lo+(hi-lo)*fraction;origin=np.zeros(3);origin[axis]=offset
            segments=trimesh.intersections.mesh_plane(mesh,normal,origin)
            record={'fraction':float(fraction),'position_m':float(offset),'contour_count':0,'enclosed_empty_regions':0,
                'material_area_m2':None,'outline_area_m2':None,'perimeter_m':None,'width_m':None,'depth_m':None,
                'circularity':None,'outer_circularity':None,'rectangularity':None,'centroid_plane_m':None,
                'open_segment_length_m':0.0,'valid_closed_section':False}
            if len(segments)==0:rows.append(record);plots.append([]);continue
            flat=segments[:,:,plane_axes]
            flat=np.round(flat/tolerance)*tolerance
            lines=[LineString(s) for s in flat if np.linalg.norm(s[1]-s[0])>tolerance*.1]
            record['width_m'],record['depth_m']=np.ptp(flat.reshape(-1,2),axis=0).tolist()
            polygons,cuts,dangles,invalid=polygonize_full(unary_union(lines))
            record['open_segment_length_m']=float(cuts.length+dangles.length+invalid.length)
            rings={}
            for polygon in polygons.geoms:
                for ring in [polygon.exterior,*polygon.interiors]:
                    p=Polygon(ring)
                    if p.is_valid and p.area>tolerance**2:rings[p.normalize().wkb]=p
            rings=list(rings.values());record['contour_count']=len(rings)
            rows_debug=[np.asarray(r.exterior.coords).tolist() for r in rings];plots.append(rows_debug)
            if not rings:rows.append(record);continue
            depth=[sum(other.contains(r) for other in rings if other is not r) for r in rings]
            record['contours']=[{'area_m2':float(r.area),'perimeter_m':float(r.length),
                'centroid_plane_m':[float(r.centroid.x),float(r.centroid.y)],
                'circularity':float(4*np.pi*r.area/r.length**2),
                'rectangularity':float(r.area/r.minimum_rotated_rectangle.area),
                'nesting_depth':d,'empty_interior_candidate':bool(d%2)} for r,d in zip(rings,depth)]
            record['enclosed_empty_regions']=sum(d%2==1 for d in depth)
            solid=GeometryCollection()
            for r in rings:solid=solid.symmetric_difference(r)
            if not solid.is_valid or record['open_segment_length_m']>tolerance*10:
                record['reason']='Open/invalid section; area and cavity interpretation withheld';rows.append(record);continue
            outers=[r for r,d in zip(rings,depth) if d==0]
            outline=unary_union(outers)
            largest=max(outers,key=lambda p:p.area)
            record.update(material_area_m2=float(solid.area),outline_area_m2=float(outline.area),perimeter_m=float(solid.length),
                circularity=float(4*np.pi*solid.area/solid.length**2) if solid.length else None,
                outer_circularity=float(4*np.pi*largest.area/largest.length**2),
                rectangularity=float(largest.area/largest.minimum_rotated_rectangle.area) if largest.minimum_rotated_rectangle.area else None,
                centroid_plane_m=[float(solid.centroid.x),float(solid.centroid.y)],valid_closed_section=True,
                dominant_outline_area_m2=float(largest.area),solid_regions=len(solid.geoms) if solid.geom_type=='MultiPolygon' else 1)
            for ring,d in zip(rings,depth):
                if d%2:
                    air=ring.difference(solid)
                    if not air.is_empty:
                        point=air.representative_point();position=np.zeros(3);position[axis]=offset;position[plane_axes]=[point.x,point.y]
                        hole_points.append({'point':position,'axis':axis,'fraction':float(fraction),'area':float(air.area)})
            rows.append(record)
        valid=[r for r in rows if r['valid_closed_section']]
        summary={'sections':len(rows),'closed_sections':len(valid),'sections_with_holes':sum(r['enclosed_empty_regions']>0 for r in valid),
            'median_outer_circularity':None,'median_rectangularity':None,'radius_variation_cv':None,'tapering_score':None,'profile':'unknown'}
        if valid:
            circular=float(np.median([r['outer_circularity'] for r in valid]));rect=float(np.median([r['rectangularity'] for r in valid]))
            radius=np.sqrt(np.array([r['dominant_outline_area_m2'] for r in valid])/np.pi)
            slope=float(np.polyfit([r['fraction'] for r in valid],radius,1)[0]) if len(valid)>1 else 0.0
            summary.update(median_outer_circularity=circular,median_rectangularity=rect,
                radius_variation_cv=float(radius.std()/radius.mean()) if radius.mean() else None,
                tapering_score=float(min(1,abs(slope)/max(radius.max(),1e-12))),
                profile='approximately_circular' if circular>=config.circularity_threshold else 'approximately_rectangular' if rect>=config.rectangularity_threshold else 'irregular_or_mixed',
                max_width_m=max(r['width_m'] for r in valid),min_width_m=min(r['width_m'] for r in valid),
                max_depth_m=max(r['depth_m'] for r in valid),min_depth_m=min(r['depth_m'] for r in valid),
                centroid_span_m=np.ptp(np.array([r['centroid_plane_m'] for r in valid]),axis=0).tolist(),
                max_contours=max(r['contour_count'] for r in valid),median_material_area_m2=float(np.median([r['material_area_m2'] for r in valid])))
        records[name]={'plane_coordinate_axes':["xyz"[i] for i in plane_axes],'summary':summary,'sections':rows};debug[name]=plots
    return records,debug,hole_points
