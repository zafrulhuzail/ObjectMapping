"""Reuse exact exported geometry/appearance matching, without semantic labels."""
import copy
import hashlib
import json
from pathlib import Path
import sys

from .evidence import MODES,geometry_fields
from .store import canonical

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/python'))
from group_geometry_appearance import group_objects, save_report

ALGORITHM = 'exact_exported_geometry_uv_material_texture_v1'


def index_archive_groups(store, scene_id, metadata_folder, report_folder):
    """Attach versioned private group evidence, leaving vectors/categories intact."""
    metadata_folder = Path(metadata_folder).resolve()
    result = group_objects(metadata_folder)
    by_runtime = {m['object_id']: (g, m) for g in result['groups'] for m in g['members']}
    updates = []
    for obj in store.objects(scene_id):
        evidence = store.evidence(scene_id, obj['object_id'])
        raw = copy.deepcopy(evidence['raw'])
        imported = raw.get('object', {})
        runtime = imported.get('original_runtime_id')
        if runtime is None:
            raise ValueError('This adapter requires archive-scoped runtime records. No IDs are guessed.')
        record = by_runtime.get(str(runtime))
        source = Path(imported.get('source_metadata', '')).resolve()
        if record:
            group, member = record
            expected = (metadata_folder / member['metadata_file']).resolve()
            if source != expected:
                raise ValueError('Grouping source differs from indexed object metadata')
            data = json.loads(source.read_text(encoding='utf-8-sig'))
            if str(data.get('runtime_object_id')) != str(runtime):
                raise ValueError('Grouping metadata ID mismatch')
            raw['retrieval_grouping'] = {
                'algorithm': ALGORITHM, 'signature': group['group_id'],
                'metadata_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'source_file': str(source),
                'provenance': 'Computed from the current archived export using the existing exact grouping module.',
                'limitations': result['limitations'],
            }
        else:
            raw.pop('retrieval_grouping', None)
        updates.append((obj['object_id'], evidence['features'], raw))
    # Validate the entire source/ID join before changing any evidence records.
    for oid, features, raw in updates:
        store.put_evidence(scene_id, oid, features, raw)
    save_report(result, report_folder)
    return {**result['summary'], 'indexed_objects': len(updates), 'scene_id': scene_id,
            'report_folder': str(Path(report_folder).resolve())}


def values_only(value):
    if isinstance(value, dict):
        return {k: values_only(v) for k, v in value.items()
                if k not in {'evidence_refs', 'derivation_method'}}
    if isinstance(value, list):
        return [values_only(v) for v in value]
    return value


def collapse_candidates(store, candidates, mode, enabled_sources=None,geometry_evidence='all'):
    """Collapse a supplied CLIP ranking without changing individual scores.

    Highest-ranked member is the visual exemplar. Active measurements must also
    match, so size, spatial or interaction differences are never borrowed across
    instances. Unknown/unindexed grouping evidence remains a singleton.
    """
    sections = MODES[mode] if enabled_sources is None else enabled_sources
    groups, keys = [], {}
    for candidate in candidates:
        evidence = store.evidence(candidate['scene_id'], candidate['object_id'])
        signature = evidence['raw'].get('retrieval_grouping', {})
        features = copy.deepcopy(evidence['features'])
        # Position is not used in geometry-only mode. Context mode separately
        # retains all member-specific relative positions/relationships.
        features.get('geometry', {}).pop('center_m', None)
        features['geometry']=geometry_fields(features.get('geometry',{}),geometry_evidence)
        if geometry_evidence=='detailed':
            frame=evidence['raw'].get('detailed_geometry_analysis',{}).get('analysis_space')
            if frame in {'local','world'}:features['geometry']['analysis_frame']=frame
        active = {s: values_only(features.get(s, {})) for s in sections}
        key = None
        if signature.get('algorithm') == ALGORITHM and signature.get('signature'):
            key = canonical([candidate['scene_id'], signature['signature'], active])
        if key is None or key not in keys:
            group = {'group_id': 'G' + str(len(groups)+1).zfill(3),
                     'representative': copy.deepcopy(candidate), 'members': [],
                     'exact_appearance_signature': signature.get('signature') if key else None}
            groups.append(group)
            if key is not None:
                keys[key] = group
        else:
            group = keys[key]
        group['members'].append(copy.deepcopy(candidate))
    summary = {'enabled': True, 'policy': 'Rank groups by their highest original CLIP member score, then select Top K groups. No scores are averaged or boosted by duplicate count.',
               'input_candidates': len(candidates), 'comparison_candidates': len(groups),
               'saved_candidate_repetitions': len(candidates)-len(groups),
               'groups': groups,
               'limitations': 'Group support does not identify a unique instance or prove the shared category. No neighbouring identities are inferred.'}
    return [g['representative'] for g in groups], summary


def expand_group_ranking(result, grouping):
    """Retain group explanations separately from expanded instance ordering."""
    lookup = {(g['representative']['scene_id'], g['representative']['object_id']): g for g in grouping['groups']}
    ranked_groups, expanded = [], []
    for row in result['reranked_results']:
        group = lookup[(row['scene_id'], row['object_id'])]
        ranked_groups.append({**row, 'group_id': group['group_id'],
                              'member_object_ids': [m['object_id'] for m in group['members']]})
        for member in group['members']:
            expanded.append({'scene_id': member['scene_id'], 'object_id': member['object_id'],
                'rank': len(expanded)+1, 'group_rank': row['rank'], 'group_id': group['group_id'],
                'representative_object_id': row['object_id'],
                'ranking_reason':row.get('ranking_reason'),
                'evidence_scope': 'Group explanation belongs to the representative. Members ordered by original CLIP rank.'})
    result['reranked_groups'] = ranked_groups
    result['reranked_results'] = expanded
    best = result['best_match']
    if best.get('object_id'):
        group = lookup[(best['scene_id'], best['object_id'])]
        result['best_group_match'] = {'group_id': group['group_id'], 'status': best['status'],
            'representative_object_id': best['object_id'], 'scene_id': best['scene_id'],
            'member_object_ids': [m['object_id'] for m in group['members']]}
        if len(group['members']) > 1:
            result['best_match'] = {'object_id': None, 'status': 'uncertain',
                'reason': 'Gemma selected an appearance group. A unique member was not established.'}
            result['uncertainties'] = [*result['uncertainties'], 'Several matching instances remain. Group support is not unique instance identification.']
    return result
