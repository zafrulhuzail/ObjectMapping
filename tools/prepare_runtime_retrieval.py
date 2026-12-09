"""Import an archived runtime metadata/capture pair without inventing Unity IDs.

Runtime IDs are scoped to this immutable export collection. They cannot resolve
objects in another Play session. Names are retained only for local inspection.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts/python'))
from semantic_retrieval.features import feature, geometry_from_mesh, spatial_from_bounds
from semantic_retrieval.indexing import resolve_file, validate_manifest
from extract_uv_texture import make_mask
from group_geometry_appearance import object_fingerprint
from semantic_retrieval.grouping import ALGORITHM


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def appearance(data, metadata, folder):
    crops, tints, warnings = [], [], []
    for submesh in data.get('submeshes', []):
        slot = submesh['material_index']
        material = data['materials'][slot]
        props = {p['name']: p for p in material.get('properties', [])}
        tint = props.get('_Color', {}).get('color')
        if tint:
            tints.append([tint[k] for k in ('r', 'g', 'b', 'a')])
        tex = props.get('_MainTex', {})
        if material.get('shader') != 'Standard' or not tex.get('texture_file'):
            warnings.append(f'Material slot {slot}: no supported Standard base texture')
            continue
        try:
            # Legacy exports do not include wrapping settings. Only accept UVs
            # already inside 0..1, where wrapping does not need to be inferred.
            mask_path = folder / f'uv-mask-{slot}.png'
            crop_path = folder / f'uv-crop-{slot}.png'
            with Image.open(resolve_file(metadata, tex['texture_file'])) as source:
                rgba = source.convert('RGBA')
            mask = make_mask(data['uv0'], submesh['indices'], rgba.size,
                             tex['scale'], tex['offset'], 'clamp')
            bounds = mask.getbbox()
            if not bounds:
                raise ValueError('UV mask is empty')
            rgba.putalpha(ImageChops.multiply(rgba.getchannel('A'), mask))
            rgba.crop(bounds).save(crop_path)
            mask.crop(bounds).save(mask_path)
            crops.append({'path': crop_path, 'tint': tint,
                          'evidence_ref': str(metadata / data['_source_file'])})
        except (ValueError, KeyError, IndexError, OSError) as exc:
            warnings.append(f'Material slot {slot}: {exc}')
    return crops, tints, warnings


def prepare(metadata, captures, output):
    metadata, captures, output = metadata.resolve(), captures.resolve(), output.resolve()
    manifest_path = metadata / 'manifest.json'
    batch_path = captures / 'batch-report.json'
    manifest, batch = load(manifest_path), load(batch_path)
    # Scope includes exact metadata and capture manifests, not a guessed session.
    digest = hashlib.sha256(manifest_path.read_bytes() + batch_path.read_bytes()).hexdigest()
    scene = 'office_archive_' + digest[:12]
    captures_by_id = {}
    for item in batch['objects']:
        oid = str(item['object_id'])
        if oid in captures_by_id:
            raise ValueError('Duplicate capture runtime ID: ' + oid)
        captures_by_id[oid] = item
    rows, geometry, inventory, seen = [], {}, [], set()
    texture_hashes={}
    output.mkdir(parents=True, exist_ok=True)
    for entry in manifest['objects']:
        runtime_id = str(entry['runtime_object_id'])
        if runtime_id in seen:
            raise ValueError('Duplicate metadata runtime ID: ' + runtime_id)
        seen.add(runtime_id)
        data = load(resolve_file(metadata, entry['file']))
        if str(data['runtime_object_id']) != runtime_id:
            raise ValueError('Metadata runtime ID mismatch')
        captured = captures_by_id.get(runtime_id)
        if not captured or not captured['success']:
            raise ValueError('Missing successful capture for ' + runtime_id)
        if entry['object_name'] != captured['object_name'] or data['object_name'] != entry['object_name']:
            raise ValueError('ID reused with different name: ' + runtime_id)
        capture_folder = captures / captured['folder']
        details_path = resolve_file(capture_folder, 'isolated-metadata.json')
        details = load(details_path)
        if str(details['object_id']) != runtime_id or details['object_name'] != entry['object_name']:
            raise ValueError('Per-object capture mismatch: ' + runtime_id)
        # This is explicitly an archive key, not a GlobalObjectId or live handle.
        oid = scene + ':runtime:' + runtime_id
        folder = output / ('runtime-' + runtime_id)
        folder.mkdir(exist_ok=True)
        images = []
        for view in details['isolated_views']:
            source = resolve_file(capture_folder, view['file'])
            target = folder / source.name
            shutil.copyfile(source, target)
            images.append({'view_id': source.stem, 'path': str(target.relative_to(output)),
                           'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
        if not images:
            raise ValueError('No isolated views: ' + runtime_id)
        source_ref = str(metadata / entry['file'])
        mesh = {'vertices': data['vertices']}
        matrix = data.get('local_to_world')
        position = data.get('position', {})
        # Some statically batched legacy exports pair original mesh vertices with
        # an identity renderer matrix. Do not silently call these world bounds.
        transform_ok = matrix and np.allclose(
            [matrix['e03'], matrix['e13'], matrix['e23']],
            [position['x'], position['y'], position['z']], atol=1e-4)
        if transform_ok:
            mesh['local_to_world'] = matrix
        measured = geometry_from_mesh(mesh, source_ref)
        geometry[oid] = measured
        limits = ['Archive-scoped runtime ID cannot resolve an object in a new Unity Play session.']
        if not transform_ok:
            limits.append('Renderer matrix conflicts with object position. Geometry remains mesh-local and has no spatial-neighbour inference.')
        data['_source_file'] = entry['file']
        grouping=None
        try:
            grouping={'algorithm':ALGORITHM,'signature':'appearance-'+object_fingerprint(data,metadata,texture_hashes),
                'metadata_sha256':hashlib.sha256((metadata/entry['file']).read_bytes()).hexdigest(),
                'source_file':source_ref,'provenance':'Computed at archive preparation from exact exported metadata and texture bytes.'}
        except ValueError as error:
            limits.append('Grouping unavailable: '+str(error))
        crops, tints, warnings = appearance(data, metadata, folder)
        limits.extend(warnings)
        features = {'geometry': measured}
        if tints and not crops:
            features['appearance'] = {'material_tints': feature(tints, 'material_tint',
                'Exported shader tints, not final shaded colour', 'measured', [source_ref])}
        rows.append({'object_id': oid, 'images': images, 'features': features,
                     'uv_texture_crops': [{**c, 'path': str(c['path'].relative_to(output))} for c in crops],
                     'original_object_name_NOT_FOR_INFERENCE': entry['object_name'],
                     'original_runtime_id': runtime_id, 'source_metadata': source_ref,
                     'source_capture_metadata': str(details_path), 'limitations': limits,
                     'retrieval_grouping':grouping})
        inventory.append({'name': entry['object_name'], 'object_id': oid,
                          'views': len(images), 'geometry_space': measured.get('coordinate_space', {}).get('value'),
                          'uv_crops': len(crops), 'limitations': limits})
        print(f'Prepared {len(rows)}/{len(manifest["objects"])}', flush=True)
    if seen != set(captures_by_id):
        raise ValueError('Metadata/capture object sets differ')
    spatial = spatial_from_bounds(geometry)
    for row in rows:
        row['features']['context'] = spatial.get(row['object_id'], {})
    result = {'scene_id': scene, 'id_scope': 'explicit_stable_id',
              'image_role': 'Five textured isolated Unity views from archived runtime export. Archive IDs are not live Unity IDs.',
              'source_fingerprint': digest, 'objects': rows}
    validate_manifest(result, output)
    destination = output / 'retrieval-manifest.json'
    destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    (output / 'inventory.json').write_text(json.dumps(inventory, indent=2), encoding='utf-8')
    table = ''.join('<tr><td>' + html.escape(x['name']) + '</td><td>' + str(x['views']) +
                    '</td><td>' + html.escape(x['object_id']) + '</td></tr>' for x in inventory)
    (output / 'inventory.html').write_text('<!doctype html><meta charset="utf-8"><title>Office database objects</title>'
        '<style>body{font:16px system-ui;margin:32px}td,th{padding:10px;border-bottom:1px solid #ddd;text-align:left}</style>'
        f'<h1>Office database objects</h1><p>{len(rows)} exported objects. '
        f'{sum(len(r["images"]) for r in rows)} isolated views. Collection: {scene}.</p>'
        '<p>Names shown for inspection. Names are withheld from anonymous Gemma evidence. '
        'Archive-scoped IDs cannot resolve live Unity objects in another session.</p>'
        '<table><tr><th>Object</th><th>Views</th><th>Archive object ID</th></tr>' + table + '</table>', encoding='utf-8')
    print(json.dumps({'manifest': str(destination), 'scene_id': scene, 'objects': len(rows),
                      'views': sum(len(r['images']) for r in rows)}))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', type=Path, required=True)
    parser.add_argument('--captures', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.metadata, args.captures, args.output)
