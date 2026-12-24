import copy
import hashlib
import unittest

import numpy as np

from experiments.rotation_revision.split_cohort import filename_hint, grouped_split, inventory_audit, voxel_content_hash


class GroupedCohortSplitTests(unittest.TestCase):
    def test_duplicate_hash_uses_voxels_not_file_encoding_or_dtype(self):
        values = np.arange(24).reshape(2,3,4)
        self.assertEqual(voxel_content_hash(values.astype('>f4')), voxel_content_hash(values.astype('<f8')))
        self.assertNotEqual(voxel_content_hash(values), voxel_content_hash(values.reshape(4,3,2)))
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            voxel_content_hash(np.array([np.nan]))

    def records(self):
        return [{'scan_id':f'scan-{i}', 'subject_id':f'subject-{i//2}', 'identity_source':'test-only supplied mapping',
                 'image_sha256':hashlib.sha256(f'image-{i}'.encode()).hexdigest(),
                 'mask_sha256':hashlib.sha256(f'mask-{i}'.encode()).hexdigest(),
                 'cohort_included':True,'cohort_source':'test-only verified cohort',
                 'acquisition_group':f'day-{i}'} for i in range(20)]

    def test_subjects_and_duplicate_images_cannot_cross_splits(self):
        rows = self.records()
        duplicate = dict(rows[0], scan_id='copy', subject_id='other', acquisition_group='other-day')
        result = grouped_split(rows + [duplicate])
        self.assertEqual(result, grouped_split(rows + [duplicate]))
        self.assertEqual(len(result['removed_exact_image_duplicates']), 1)
        for key in ['subject_id','image_sha256','acquisition_group']:
            observed = {}
            for row in result['records']:
                self.assertIn(row['split'], {'train','validation','test'})
                self.assertEqual(observed.setdefault(row[key], row['split']), row['split'])
        self.assertEqual(set(result['scans_by_split']), {'train','validation','test'})

    def test_conflicting_annotations_are_quarantined(self):
        rows = self.records()
        rows.append(dict(rows[0], scan_id='conflict', mask_sha256=rows[1]['mask_sha256']))
        with self.assertRaisesRegex(ValueError, 'conflicting annotations'):
            grouped_split(rows)

    def test_unknown_patients_cannot_be_claimed_independent(self):
        rows = self.records()
        for row in rows:
            row.pop('subject_id'); row.pop('identity_source')
        with self.assertRaisesRegex(ValueError, 'identities are unavailable'):
            grouped_split(rows)
        result = grouped_split(rows, 'acquisition')
        self.assertIn('unverified', result['scope'])

    def test_related_acquisitions_are_grouped_and_inputs_unchanged(self):
        rows = self.records()
        rows[4]['acquisition_group'] = rows[0]['acquisition_group']
        before = copy.deepcopy(rows)
        result = grouped_split(rows)
        chosen = {r['scan_id']:r['split'] for r in result['records']}
        self.assertEqual(chosen['scan-0'], chosen['scan-4'])
        self.assertEqual(rows, before)

    def test_filename_hints_do_not_establish_protocol_or_identity(self):
        self.assertEqual(filename_hint('1.21_CyberKnife_head_20100101120000_2.nii.gz'), 'head_or_brain_named_other')
        self.assertEqual(filename_hint('Brain_Routine_BODY.nii.gz'), 'body_named')
        result = inventory_audit([{'image_path':'a/1.21.nii.gz','mask_exists':True},
                                  {'image_path':'b/1.21.nii.gz','mask_exists':True}])
        self.assertEqual(result['same_name_candidate_groups'], 1)
        self.assertFalse(result['patient_independent_split_ready'])


if __name__ == '__main__':
    unittest.main()
