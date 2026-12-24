"""Prepare/freeze a provisional scan cohort and run the complete resumable queue.

No keep-alive or service-limit bypass. Relaunch the same pinned source/command
after a Colab disconnect to rebuild the cache and resume completed epochs.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .prepare_scan_disjoint import prepare
from .protocol import read_plan
from .run import write_json


def now():
    return datetime.now(timezone.utc).isoformat()


def training_complete(folder, epochs):
    history = folder/'history.jsonl'
    if not history.exists() or not (folder/'last.pt').exists() or not (folder/'best.pt').exists():
        return False
    records = []
    for line in history.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return bool(records and records[-1]['epoch'] >= epochs)


def work(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    state = {'status':'RUNNING','scope':'provisional_scan_disjoint','pid':os.getpid(),'started_at':now()}

    def status(stage, **extra):
        state.update(stage=stage, updated_at=now(), **extra)
        write_json(output/'status.json', state)
        print(json.dumps(state), flush=True)

    try:
        plan_source = Path(__file__).with_name('plan.provisional_scan_disjoint.json')
        plan_path = output/'plan.json'
        if plan_path.exists() and plan_path.read_bytes() != plan_source.read_bytes():
            raise ValueError('Frozen experiment plan differs from source; no silent change or overwrite')
        if not plan_path.exists():
            plan_path.write_bytes(plan_source.read_bytes())
        plan = read_plan(plan_path)
        status('PREPARING_COHORT', patient_independence_verified=False, cohort_description=plan['cohort_description'])
        cohort = prepare(args.inventory, output/'cohort', args.cache, plan['cohort_sampling']['scan_limit'])
        status('COHORT_READY', scans_by_split=cohort['scans_by_split'], slice_counts_by_split=cohort['slice_counts_by_split'])
        common = ['--plan',str(plan_path),'--manifest',str(output/'cohort/manifest.csv'),
                  '--data-root',str(Path(args.cache).resolve()),'--dataset','ct']
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')

        def execute(stage, command):
            status(stage)
            subprocess.run(command, check=True, env=env)

        execute('AUDITING_MANIFEST', [sys.executable,'-u','-m','experiments.rotation_revision.run','audit',*common])
        for seed in plan['seeds']:
            for arm in plan['arms']:
                run_dir = output/'runs/ct'/arm/f'seed_{seed}'
                options = [*common,'--arm',arm,'--seed',str(seed),'--output',str(output/'runs'),'--device','cuda:0']
                if not training_complete(run_dir, plan['epochs']):
                    resume = (run_dir/'last.pt').exists() and (run_dir/'best.pt').exists()
                    if run_dir.exists() and any(run_dir.iterdir()) and not resume:
                        archive = output/'interrupted_before_first_checkpoint'
                        archive.mkdir(exist_ok=True)
                        run_dir.rename(archive/(arm+f'_seed_{seed}_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')))
                    command = [sys.executable,'-u','-m','experiments.rotation_revision.run','train',*options]
                    if resume:
                        command.append('--resume')
                    execute(f'TRAINING/{arm}/seed_{seed}', command)
                summary = run_dir/'evaluation_test/summary.json'
                if not summary.exists():
                    # An interrupted evaluation has no complete summary. Preserve it and rerun.
                    partial = run_dir/'evaluation_test'
                    if partial.exists():
                        partial.rename(run_dir/('evaluation_interrupted_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')))
                    execute(f'EVALUATING/{arm}/seed_{seed}',
                        [sys.executable,'-u','-m','experiments.rotation_revision.run','evaluate',*options])
        if not (output/'comparison/summary_across_seeds.json').exists():
            if (output/'comparison').exists():
                (output/'comparison').rename(output/('comparison_interrupted_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')))
            execute('COMPARING_PROVISIONAL_RUNS', [sys.executable,'-u','-m','experiments.rotation_revision.compare',
                '--root',str(output/'runs'),'--plan',str(plan_path),'--dataset','ct','--split','test','--output',str(output/'comparison')])
        status('COMPLETED', status='COMPLETED', finished_at=now())
    except BaseException as error:
        status('STOPPED', status='FAILED', error=str(error), error_type=type(error).__name__, finished_at=now())
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--cache', required=True)
    args = parser.parse_args()
    token = hashlib.sha256(str(Path(args.output).resolve()).encode()).hexdigest()[:24]
    with open('/tmp/brainct_scan_'+token+'.lock','w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('This experiment already has an active worker; duplicate GPU queue refused')
        work(args)


if __name__ == '__main__':
    main()
