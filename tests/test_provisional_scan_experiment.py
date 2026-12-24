import argparse
import csv
import importlib.util
import json
import shutil
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.rotation_revision.data import read_manifest
from experiments.rotation_revision.compare import compare
from experiments.rotation_revision.match_capacity import plain_parameters
from experiments.rotation_revision.protocol import read_plan
from experiments.rotation_revision.run import train, evaluate


class ProvisionalProtocolTests(unittest.TestCase):
    def test_all_arms_share_loss_budget_and_full_width(self):
        plan = read_plan('experiments/rotation_revision/plan.provisional_scan_disjoint.json')
        self.assertEqual({a['loss'] for a in plan['arms'].values()}, {'focal_dice_boundary'})
        self.assertEqual(plan['batch_size']*plan['accumulation'],32)
        self.assertEqual(plan['epochs'],150)
        self.assertEqual(plan['bootstrap_repeats'],0)
        self.assertEqual(plan['arms']['ct_se2_rot']['base_channels'],32)
        self.assertEqual(plan['arms']['plain_rot']['base_channels'],74)

    @unittest.skipUnless(importlib.util.find_spec('albumentations'), 'Pinned augmentation environment required: run in Colab')
    def test_training_and_outputs_do_not_claim_patient_independence(self):
        before = torch.get_num_threads(); torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                rows=[]
                for split in ['train','validation','test']:
                    for z in range(2):
                        image=np.arange(1024,dtype=np.float32).reshape(32,32)
                        mask=np.zeros((32,32),np.uint8); mask[10:15,10:15]=1
                        image_path=root/f'{split}_{z}_img.npy';mask_path=root/f'{split}_{z}_mask.npy'
                        np.save(image_path,image);np.save(mask_path,mask)
                        rows.append(dict(subject_id='acq_'+split,patient_id='scan_'+split,dataset='ct',split=split,
                            slice_index=z,image_path=str(image_path),mask_path=str(mask_path),spacing_x_mm=.5,
                            spacing_y_mm=.5,spacing_z_mm=2.,geometry_source='synthetic fixture',
                            identity_level='acquisition_proxy_not_patient',result_scope='provisional_scan_disjoint'))
                manifest=root/'manifest.csv'
                with manifest.open('w',newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
                plan=read_plan('experiments/rotation_revision/plan.provisional_scan_disjoint.json')
                plan.update(epochs=1,seeds=[42],evaluation_angles=[0,90],activation_checkpointing=True)
                for arm in plan['arms'].values():arm['base_channels']=1
                plan['capacity_match']={'plain_width':1,'reference_parameters':plain_parameters(3,1),'tolerance':.1}
                path=root/'plan.json';path.write_text(json.dumps(plan))
                args=argparse.Namespace(plan=str(path),manifest=str(manifest),data_root=str(root),dataset='ct',
                    arm='plain_rot',seed=42,output=str(root/'runs'),device='cpu',resume=False,split='test',save_predictions=False)
                train(args);evaluate(args)
                output=root/'runs/ct/plain_rot/seed_42/evaluation_test'
                self.assertTrue((output/'scan_metrics.csv').exists())
                self.assertFalse((output/'patient_metrics.csv').exists())
                result=json.loads((output/'summary.json').read_text())
                self.assertFalse(result['subject_independence_verified'])
                self.assertEqual(result['subject_bootstrap_ci95'],{})
                self.assertIn('scan_mean_dice',result['native_full_fov'])
                self.assertNotIn('patient_mean_dice',result['native_full_fov'])
                # Reuse fixture output solely to exercise aggregation labels/provenance.
                source=output.parent
                for name,arm in plan['arms'].items():
                    destination=root/f'aggregation/ct/{name}/seed_42'
                    shutil.copytree(source,destination)
                    for filename in ['run.json','evaluation_test/summary.json']:
                        file=destination/filename; payload=json.loads(file.read_text())
                        payload['identity']['arm_name']=name
                        if filename=='run.json':payload['arm']=arm
                        file.write_text(json.dumps(payload))
                compare(root/'aggregation',plan,'ct','test',root/'comparison')
                self.assertTrue((root/'comparison/provisional_by_run.csv').exists())
                differences=json.loads((root/'comparison/paired_dice_differences.json').read_text())
                self.assertEqual(differences['contrasts']['interaction']['ci95_lower'],None)
                self.assertIn('mean_acquisition_group_dice_difference',differences['contrasts']['interaction'])
        finally:
            torch.set_num_threads(before)


@unittest.skipUnless(importlib.util.find_spec('nibabel'),'nibabel required for original-volume tests')
class OriginalNiftiPreparationTests(unittest.TestCase):
    def test_full_volume_geometry_dedup_grouping_and_frozen_cache_regeneration(self):
        import nibabel as nib
        from experiments.rotation_revision.prepare_scan_disjoint import load_volume, prepare
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'source';source.mkdir()
            inventory=[]
            for i in range(1,7):
                image=source/f'1.21_Brain_Routine_2020010{i}120000_2.nii.gz'
                mask=image.with_name(image.name[:-7]+'.seg.nii.gz')
                values=np.full((512,512,3),i,np.float32)
                target=np.zeros_like(values);target[200:210,200:210,:]=1
                for path,array in [(image,values),(mask,target)]:
                    volume=nib.Nifti1Image(array,np.diag([-.5,.5,2.,1.]))
                    volume.header.set_xyzt_units('mm');nib.save(volume,path)
                inventory.append(dict(source_group='source',image_path=str(image),mask_path=str(mask),mask_exists=True))
            records=root/'inventory.json';records.write_text(json.dumps(inventory))
            output,cache=root/'output',root/'cache'
            first=prepare(records,output,cache,limit=6)
            rows=read_manifest(output/'manifest.csv',cache,'ct')
            self.assertEqual(len(rows),18)
            self.assertEqual(set(r['split'] for r in rows),{'train','validation','test'})
            self.assertEqual(len({r['image_sha256'] for r in first['records']}),6)
            self.assertTrue(all(r['shape_zyx']==[3,512,512] for r in first['records']))
            Path(rows[0]['image_path']).unlink()
            restored=prepare(records,output,cache,limit=6)
            self.assertEqual(first['data_audit']['data_sha256'],restored['data_audit']['data_sha256'])
            wrong=nib.load(inventory[0]['mask_path'])
            affine=wrong.affine.copy();affine[0,3]+=1
            shifted=nib.Nifti1Image(wrong.get_fdata(),affine);shifted.header.set_xyzt_units('mm')
            nib.save(shifted,inventory[0]['mask_path'])
            with self.assertRaisesRegex(ValueError,'affine mismatch'):
                load_volume(inventory[0])


if __name__=='__main__':unittest.main()
