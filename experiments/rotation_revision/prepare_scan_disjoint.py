"""Freeze an explicitly provisional, resource-bounded original-NIfTI cohort.

Filename head/brain hints are inclusion rules, not proof of NCCT status.
Acquisition-day proxies are grouping units, never invented patient identities.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil

import nibabel as nib
import numpy as np

from .data import audit_data, read_manifest
from .run import write_csv, write_json
from .split_cohort import filename_hint, grouped_split, voxel_content_hash


SCOPE = 'provisional_scan_disjoint'
DESCRIPTION = ('Provisional deterministic head/brain-filename NIfTI subset; native full volumes; '
               'NCCT status and patient independence unverified; acquisition-day grouped; '
               'not the historical NTUH test cohort or a clinical validation result')


def acquisition_day(name):
    match = re.search(r'_(\d{14})_\d+\.nii\.gz$', name)
    if not match:
        raise ValueError('No unambiguous filename acquisition timestamp')
    return datetime.strptime(match[1], '%Y%m%d%H%M%S').strftime('%Y%m%d')


def load_volume(record):
    image, mask = nib.load(record['image_path']), nib.load(record['mask_path'])
    if len(image.shape) != 3 or image.shape != mask.shape:
        raise ValueError('Image/mask must be matching 3D volumes')
    if image.header.get_xyzt_units()[0] != 'mm' or mask.header.get_xyzt_units()[0] != 'mm':
        raise ValueError('Both image and mask require explicit mm spatial units')
    if not np.allclose(image.affine, mask.affine, rtol=0, atol=1e-4):
        raise ValueError('Image/mask affine mismatch')
    axes = image.affine[:3, :3]
    gram = axes.T @ axes
    if not np.allclose(gram, np.diag(np.diag(gram)), rtol=0, atol=1e-4):
        raise ValueError('Sheared grids need an explicit resampling protocol')
    if not np.allclose(np.linalg.norm(axes, axis=0), image.header.get_zooms()[:3], atol=1e-4):
        raise ValueError('Header spacing and affine disagree')
    image, mask = nib.as_closest_canonical(image), nib.as_closest_canonical(mask)
    if image.shape[:2] != (512, 512) or image.shape[2] < 3:
        raise ValueError('Require native 512x512 axial grid and at least three slices; no resizing')
    values = image.get_fdata(dtype=np.float32).transpose(2, 1, 0).copy()
    target = mask.get_fdata(dtype=np.float32).transpose(2, 1, 0)
    if not np.isfinite(values).all() or not np.isfinite(target).all() or not set(np.unique(target)).issubset({0, 1}):
        raise ValueError('Require finite image and binary 0/1 annotation; no inferred label remapping')
    target = target.astype(np.uint8)
    spacing = list(map(float, image.header.get_zooms()[:3]))
    return values, target, {'image_sha256': voxel_content_hash(values), 'mask_sha256': voxel_content_hash(target),
                            'shape_zyx': list(values.shape), 'spacing_xyz_mm': spacing}


def cache_volume(record, cache, values, target):
    folder = cache / record['scan_id']
    folder.mkdir(parents=True, exist_ok=True)
    required = values.nbytes + target.nbytes + len(values) * 512
    if shutil.disk_usage(cache).free < required + 8 * 1024**3:
        raise RuntimeError('Insufficient cache disk; reserve at least 8 GiB, never silently resize/subsample slices')
    for z, (image, mask) in enumerate(zip(values, target)):
        np.save(folder / f'z{z:05d}_img.npy', image, allow_pickle=False)
        np.save(folder / f'z{z:05d}_mask.npy', mask, allow_pickle=False)


def expand_rows(records):
    rows = []
    for scan in sorted(records, key=lambda r: r['scan_id']):
        x, y, z = scan['spacing_xyz_mm']
        for index in range(scan['shape_zyx'][0]):
            rows.append({'subject_id': 'acq_' + scan['split_group'][:24], 'patient_id': scan['scan_id'],
                'dataset': 'ct', 'split': scan['split'], 'slice_index': index,
                'image_path': f"{scan['scan_id']}/z{index:05d}_img.npy",
                'mask_path': f"{scan['scan_id']}/z{index:05d}_mask.npy",
                'spacing_x_mm': x, 'spacing_y_mm': y, 'spacing_z_mm': z,
                'geometry_source': 'NIfTI_mm_affine_verified_canonical_RAS_transposed_to_zyx_no_resampling',
                'identity_level': 'acquisition_proxy_not_patient', 'result_scope': SCOPE})
    return rows


def prepare(inventory, output, cache, limit=24):
    output, cache = Path(output), Path(cache)
    output.mkdir(parents=True, exist_ok=True); cache.mkdir(parents=True, exist_ok=True)
    certificate, manifest = output/'cohort.json', output/'manifest.csv'
    if certificate.exists():
        frozen = json.loads(certificate.read_text())
        if frozen['scan_limit'] != limit or frozen['scope'] != SCOPE:
            raise ValueError('Frozen cohort configuration differs; use a new output directory')
        if not manifest.exists():
            raise RuntimeError('Frozen cohort lacks manifest; do not regenerate a new split')
        for scan in frozen['records']:
            expected = [cache/scan['scan_id']/f'z{z:05d}_{kind}.npy'
                        for z in range(scan['shape_zyx'][0]) for kind in ['img','mask']]
            if not all(p.is_file() for p in expected):
                values, target, info = load_volume(scan)
                if any(info[k] != scan[k] for k in info):
                    raise ValueError('Frozen original volume changed; cache regeneration refused')
                cache_volume(scan, cache, values, target)
        actual = audit_data(read_manifest(manifest, cache, 'ct'))
        if actual['data_sha256'] != frozen['data_audit']['data_sha256']:
            raise ValueError('Cache content changed since cohort freeze')
        return frozen
    if manifest.exists():
        raise RuntimeError('Incomplete freeze detected; review output before rebuilding')
    source = json.loads(Path(inventory).read_text())
    by_name = defaultdict(list)
    for row in source:
        if row['mask_exists'] and filename_hint(row['image_path']) in {'routine_head_brain_named','head_or_brain_named_other'}:
            by_name[Path(row['image_path']).name].append(row)
    names = sorted(by_name, key=lambda name: hashlib.sha256(('42:'+name).encode()).hexdigest())
    selected, rejected, hashes, conflicts = [], [], {}, set()
    for name in names:
        if len(selected) >= limit:
            break
        try:
            day = acquisition_day(name)
            copies = sorted(by_name[name], key=lambda r: r['image_path'])
            values, target, info = load_volume(copies[0])
            for copy in copies[1:]:
                duplicate_values, duplicate_target, other = load_volume(copy)
                del duplicate_values, duplicate_target
                if other != info:
                    raise ValueError('Same-basename copies differ in content/geometry; quarantined')
            digest = info['image_sha256']
            if digest in conflicts:
                raise ValueError('Image belongs to an annotation-conflict quarantine')
            if digest in hashes:
                existing = hashes[digest]
                if existing['mask_sha256'] != info['mask_sha256']:
                    selected.remove(existing); conflicts.add(digest)
                    raise ValueError('Identical voxel image has conflicting annotation; both quarantined')
                rejected.append({'image_path': copies[0]['image_path'], 'reason': 'exact_voxel_duplicate'})
                continue
            record = {**copies[0], **info, 'scan_id': 'scan_'+digest[:24],
                'acquisition_group': 'filename_day_'+day, 'cohort_included': True,
                'cohort_source': 'provisional head/brain filename rule; clinical protocol unverified'}
            cache_volume(record, cache, values, target)
            selected.append(record); hashes[digest] = record
            print(json.dumps({'preparing_scans': len(selected), 'target_scans': limit,
                              'slices': len(values), 'scan_id': record['scan_id']}), flush=True)
        except (ValueError, OSError) as error:
            rejected.append({'image_path': by_name[name][0]['image_path'], 'reason': str(error)})
            print(json.dumps({'rejected_candidates': len(rejected), 'reason': str(error)}), flush=True)
    if len(selected) != limit:
        write_json(output/'preparation_failure.json', {'retained':len(selected),'requested':limit,'rejected':rejected})
        raise ValueError('Not enough eligible full volumes; no smaller cohort silently substituted')
    split = grouped_split(selected, unit='acquisition', seed=42)
    rows = expand_rows(split['records'])
    temporary = output/'manifest.csv.tmp'
    write_csv(temporary, rows)
    data_audit = audit_data(read_manifest(temporary, cache, 'ct'))
    frozen = {**split, 'scope':SCOPE, 'description':DESCRIPTION, 'scan_limit':limit,
              'candidate_unique_names':len(names),'rejected':rejected,'data_audit':data_audit,
              'slice_counts_by_split':dict(Counter(r['split'] for r in rows)),
              'identity_note':'Legacy CSV subject_id stores acquisition-group proxy; patient_id stores scan_id. Neither is verified patient identity.'}
    write_json(certificate, frozen)
    temporary.replace(manifest)
    return frozen


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--cache', required=True); parser.add_argument('--scan-limit', type=int, default=24)
    args = parser.parse_args()
    result = prepare(args.inventory, args.output, args.cache, args.scan_limit)
    print(json.dumps({k:result[k] for k in ['scope','scan_limit','scans_by_split','slice_counts_by_split']},indent=2))
