"""Group whole acquisitions/subjects before expanding slices; never infer a patient ID.

Acquisition splits are explicitly exploratory. Their grouping identifiers must
not be relabeled as patient identities in tables or confidence intervals.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def voxel_content_hash(array):
    """Hash scaled numeric voxels and shape, independently of gzip/header bytes.

    Caller supplies the scaled volume, not compressed file bytes. Stream along
    its first axis so float64 canonicalization does not duplicate a whole scan.
    """
    values = np.asanyarray(array)
    if values.ndim < 1 or values.dtype.kind not in 'biuf':
        raise ValueError('Expected a numeric voxel array')
    digest = hashlib.sha256(json.dumps(list(values.shape)).encode())
    for row in values:
        canonical = np.array(row, dtype='<f8', order='C', copy=True)
        if not np.isfinite(canonical).all():
            raise ValueError('Nonfinite voxels cannot define duplicate identity')
        canonical[canonical == 0] = 0  # Normalize negative zero.
        digest.update(canonical.tobytes())
    return digest.hexdigest()


def filename_hint(path):
    name = Path(path).name.lower()
    if any(word in name for word in ['body', 'chest', 'abdomen', 'pelvis']):
        return 'body_named'
    if any(word in name for word in ['angio', 'perfusion', 'contrast', 'cta_']):
        return 'contrast_or_angiography_named'
    if re.search(r'(brain|head)[ _-]*routine', name):
        return 'routine_head_brain_named'
    if any(word in name for word in ['head', 'brain']):
        return 'head_or_brain_named_other'
    return 'unspecified_other'


def inventory_audit(records):
    names = defaultdict(list)
    for record in records:
        names[Path(record['image_path']).name].append(record)
    duplicated = [rows for rows in names.values() if len(rows) > 1]
    return {'image_files': len(records), 'paired_filenames': sum(bool(r['mask_exists']) for r in records),
            'unique_basenames': len(names), 'same_name_candidate_groups': len(duplicated),
            'same_name_candidates_are_not_content_verified_duplicates': True,
            'filename_hints_not_confirmed_protocol': dict(Counter(filename_hint(r['image_path']) for r in records)),
            'verified_subject_id_records': sum(bool(r.get('subject_id') and r.get('identity_source')) for r in records),
            'patient_independent_split_ready': False}


def grouped_split(records, unit='subject', seed=42):
    """Deduplicate verified content, union related groups, then split 70/15/15.

    Input records need an explicit cohort inclusion decision and actual image
    and annotation content hashes. No filename hint is an inclusion decision.
    """
    if unit not in {'subject', 'acquisition'}:
        raise ValueError('Specify subject or acquisition grouping')
    if not records:
        raise ValueError('No cohort records')
    records = [dict(r) for r in records]
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        parent[find(b)] = find(a)

    seen, image_labels, identifiers = {}, {}, set()
    for i, row in enumerate(records):
        required = ['scan_id', 'image_sha256', 'mask_sha256', 'cohort_source']
        if any(not row.get(k) for k in required) or row.get('cohort_included') is not True:
            raise ValueError('Every scan needs hashes and an explicit sourced cohort inclusion decision')
        if row['scan_id'] in identifiers:
            raise ValueError('Duplicate scan identifier')
        identifiers.add(row['scan_id'])
        if not re.fullmatch('[0-9a-f]{64}', row['image_sha256']) or not re.fullmatch('[0-9a-f]{64}', row['mask_sha256']):
            raise ValueError('Content hashes must be SHA256 hex values')
        subject = row.get('subject_id')
        if subject and not row.get('identity_source'):
            raise ValueError('Subject identity must have a source')
        if unit == 'subject' and (not subject or not row.get('identity_source')):
            raise ValueError('Patient-independent split blocked: subject identities are unavailable')
        if unit == 'acquisition' and not row.get('acquisition_group'):
            raise ValueError('Acquisition split needs an explicit acquisition_group; never substitute a folder')
        digest = row['image_sha256']
        if digest in image_labels and image_labels[digest] != row['mask_sha256']:
            raise ValueError('Identical image content has conflicting annotations; quarantine for review')
        image_labels[digest] = row['mask_sha256']
        keys = [('image', digest)]
        if subject:
            keys.append(('subject', subject))
        if row.get('acquisition_group'):
            keys.append(('acquisition', row['acquisition_group']))
        for key in keys:
            if key in seen:
                union(i, seen[key])
            else:
                seen[key] = i
    components = defaultdict(list)
    for i, row in enumerate(records):
        components[find(i)].append(row)
    groups = sorted(components.values(), key=lambda rs: sorted(r['scan_id'] for r in rs))
    if len(groups) < 3:
        raise ValueError('Fewer than three independent groups; cannot form train/validation/test')
    order = np.random.default_rng(seed).permutation(len(groups))
    n_val = max(1, round(.15 * len(groups)))
    n_test = max(1, round(.15 * len(groups)))
    mapping = {int(g): ('validation' if j < n_val else 'test' if j < n_val+n_test else 'train')
               for j, g in enumerate(order)}
    result, duplicates = [], []
    for i, group in enumerate(groups):
        token = hashlib.sha256(json.dumps(sorted(r['scan_id'] for r in group)).encode()).hexdigest()
        kept = {}
        for row in sorted(group, key=lambda r: r['scan_id']):
            digest = row['image_sha256']
            if digest in kept:
                duplicates.append({'removed_scan_id': row['scan_id'], 'kept_scan_id': kept[digest]})
            else:
                kept[digest] = row['scan_id']
                result.append({**row, 'split': mapping[i], 'split_group': token})
    return {'scope': 'patient_independent' if unit == 'subject' else 'exploratory_acquisition_disjoint_subject_independence_unverified',
            'seed': seed, 'grouping_unit': unit, 'groups': len(groups), 'records': result,
            'removed_exact_image_duplicates': duplicates,
            'scans_by_split': dict(Counter(r['split'] for r in result))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--unit', choices=['subject', 'acquisition'], default='subject')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    rows = json.loads(Path(args.input).read_text())
    result = inventory_audit(rows) if args.audit_only else grouped_split(rows, args.unit)
    with Path(args.output).open('x') as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k not in ['records','removed_exact_image_duplicates']}, indent=2))
