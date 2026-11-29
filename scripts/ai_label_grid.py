"""Submit and monitor the AI-label grid on Slurm; all state stays in a private run folder.

Run submit-pilot only after data auditing. Run monitor after that pilot passes;
its eight-model screen, two finalists and frozen human evaluation are chained.
The monitor can resume using authoritative Slurm job IDs without duplicate jobs.
"""
import argparse
import hashlib
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import time

from cs163_rfi.ai_label_training import candidates, freeze_selection, identity
from cs163_rfi.real_scaling import sha256, write_json

ACTIVE = {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'RESIZING', 'REQUEUED'}


def job_state(job_id):
    """Prefer the live queue; an observation failure never implies termination."""
    queue = subprocess.run(['squeue', '-h', '-j', str(job_id), '-o', '%i|%T'], capture_output=True, text=True)
    if queue.returncode == 0 and queue.stdout.strip():
        return dict(terminal=False, successful=False, records=queue.stdout.strip().splitlines())
    account = subprocess.run(['sacct', '-n', '-X', '-P', '-j', str(job_id),
                              '--format=JobIDRaw,State,ExitCode'], capture_output=True, text=True)
    if account.returncode or not account.stdout.strip():
        return dict(terminal=False, successful=False, records=[], observation='awaiting_accounting')
    rows = [line.split('|') for line in account.stdout.strip().splitlines() if line.strip()]
    states = [row[1].split()[0].split('+')[0] for row in rows]
    terminal = not any(s in ACTIVE for s in states)
    return dict(terminal=terminal,
                successful=terminal and all(s == 'COMPLETED' and row[2] == '0:0' for s, row in zip(states, rows)),
                records=account.stdout.strip().splitlines())


def submit(args, action, *, phase=None, names=None):
    token = hashlib.sha256(str(args.run).encode()).hexdigest()[:10]
    job_name = f'ai-{token}-{phase or action}'
    existing = subprocess.run(['sacct', '-n', '-X', '-P', '--starttime', 'now-7days',
                               '--name', job_name, '--format=JobID'], capture_output=True, text=True)
    if existing.returncode: raise RuntimeError('Cannot inspect prior submissions safely.')
    # Logical array IDs share a parent; JobIDRaw can be a different physical
    # allocation ID for every task and would falsely identify duplicate jobs.
    ids = {line.split('|')[0].strip().split('_')[0] for line in existing.stdout.splitlines() if line.strip()}
    live = subprocess.run(['squeue', '-h', '--name', job_name, '-o', '%i'], capture_output=True, text=True)
    if live.returncode: raise RuntimeError('Cannot inspect live submissions safely.')
    ids.update(line.strip().split('_')[0] for line in live.stdout.splitlines() if line.strip())
    if len(ids) > 1: raise ValueError('Multiple matching Slurm jobs exist; inspect before proceeding.')
    if ids: return ids.pop()  # Covers a crash after sbatch but before state persistence.
    environment = dict(os.environ, RFI_AI_REPO=str(args.repo), RFI_AI_PYTHON=str(args.python),
        RFI_AI_PROTOCOL=str(args.protocol), RFI_AI_PLAN=str(args.plan), RFI_AI_RUN=str(args.run),
        RFI_AI_CHECKPOINTS=str(args.checkpoints), RFI_AI_ACTION=action, RFI_AI_WORKERS=str(args.workers))
    command = ['sbatch', '--parsable', '--account', args.account, '--partition', args.partition,
               '--gres', f'gpu:{args.gpu}:1', '--job-name', job_name,
               '--output', str(args.run/'logs/%x-%A_%a.log')]
    if action == 'train':
        file = args.run/f'{phase}_candidates.json'; write_json(file, names)
        environment.update(RFI_AI_PHASE=phase, RFI_AI_CANDIDATES=str(file))
        command += ['--array', f'0-{len(names)-1}%{args.parallel}',
                    '--time', '00:45:00' if phase == 'screen' else '03:00:00']
    else: command += ['--time', '00:20:00']
    command.append(str(args.repo/'slurm/ai_label_grid.sh'))
    result = subprocess.run(command, env=environment, check=True, capture_output=True, text=True)
    job_id = result.stdout.strip().split(';')[0]
    if not job_id.isdecimal(): raise ValueError('Unexpected sbatch job identifier.')
    return job_id


def wait_job(job_id, args, state, state_file):
    while True:
        observation = job_state(job_id)
        state['last_observation'] = dict(job_id=job_id, timestamp=time.time(), **observation)
        write_json(state_file, state)
        print(json.dumps(dict(stage=state['stage'], **state['last_observation'])), flush=True)
        if observation['terminal']:
            if not observation['successful']:
                raise RuntimeError(f'Slurm job {job_id} failed; inspect its private logs before restarting.')
            return
        time.sleep(args.poll_seconds)


def screen_finalists(args, plan):
    """Reuse the immutable screen decision after finalists update their weights.

    Initial selection verifies each screening checkpoint. Continuation replaces
    best.pt, so a controller restart must validate the frozen screening metadata
    instead of comparing the newer checkpoint with its screening fingerprint.
    """
    file = args.run/'finalists.json'
    if not file.exists():
        return freeze_selection(args.protocol, args.plan, args.run, args.checkpoints, phase='screen')
    bound = identity(args.protocol, args.plan)
    rows = []
    for name in candidates(plan):
        row = json.loads((args.run/name/'screen_result.json').read_text())
        if (row['identity'] != bound or row['phase'] != 'screen' or row['candidate'] != name
                or row['epochs'] != plan['screen']['epochs_per_candidate']
                or not math.isfinite(row['validation']['pixel_ap'])):
            raise ValueError('Frozen screening metadata differs from the completed grid.')
        rows.append(row)
    rows.sort(key=lambda row: (-row['validation']['pixel_ap'], row['candidate']))
    expected = dict(identity=bound, phase='screen',
                    candidates=[row['candidate'] for row in rows[:plan['screen']['retain_candidates']]],
                    test_used_for_selection=False,
                    results=[dict(candidate=row['candidate'], validation_ap=row['validation']['pixel_ap'],
                                  checkpoint_sha256=row['checkpoint_sha256'], best_epoch=row['best_epoch'])
                             for row in rows])
    frozen = json.loads(file.read_text())
    if frozen != expected:
        raise ValueError('Frozen finalists differ from the original screening metadata.')
    return frozen


def monitor(args):
    args.run.mkdir(parents=True, exist_ok=True); (args.run/'logs').mkdir(exist_ok=True)
    lock = (args.run/'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    bound = dict(**identity(args.protocol, args.plan),
                 controller_sha256=sha256(__file__), slurm_sha256=sha256(args.repo/'slurm/ai_label_grid.sh'),
                 submission=dict(gpu=args.gpu, account=args.account, partition=args.partition, workers=args.workers, python=str(args.python)))
    file = args.run/'controller.json'
    state = json.loads(file.read_text()) if file.exists() else dict(identity=bound, stage='not_started', jobs={})
    if state['identity'] != bound: raise ValueError('Controller data/code identity changed; audit before resume.')
    try:
        if args.action == 'submit-pilot':
            if 'pilot' not in state['jobs']:
                state['stage'] = 'pilot'; state['jobs']['pilot'] = submit(args, 'pilot'); write_json(file, state)
            print(json.dumps(state)); return
        if 'pilot' in state['jobs']: wait_job(state['jobs']['pilot'], args, state, file)
        report = json.loads((args.run/'pilot.json').read_text())
        if not report['passed'] or report['identity'] != identity(args.protocol, args.plan):
            raise ValueError('A matching passed native pilot is required before screening.')
        plan = json.loads(args.plan.read_text())
        if 'screen' not in state['jobs']:
            state['stage'] = 'screen'; state['jobs']['screen'] = submit(args, 'train', phase='screen', names=list(candidates(plan)))
            write_json(file, state)
        wait_job(state['jobs']['screen'], args, state, file)
        finalists = screen_finalists(args, plan)
        if 'final' not in state['jobs']:
            state['stage'] = 'final'; state['jobs']['final'] = submit(args, 'train', phase='final', names=finalists['candidates'])
            write_json(file, state)
        wait_job(state['jobs']['final'], args, state, file)
        freeze_selection(args.protocol, args.plan, args.run, args.checkpoints, phase='final')
        if 'human_test' not in state['jobs']:
            state['stage'] = 'human_test'; state['jobs']['human_test'] = submit(args, 'test'); write_json(file, state)
        wait_job(state['jobs']['human_test'], args, state, file)
        result = json.loads((args.run/'human_test_result.json').read_text())
        if result['identity'] != identity(args.protocol, args.plan): raise ValueError('Final report identity mismatch.')
        subprocess.run([str(args.python), str(args.repo/'scripts/plot_ai_label_grid.py'), '--run', str(args.run)], check=True)
        state['stage'] = 'complete'; write_json(file, state)
    except Exception as error:
        state.update(stage='failed', error=str(error)); write_json(file, state); raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('submit-pilot', 'monitor'))
    for name in ('protocol', 'plan', 'run', 'checkpoints', 'repo', 'python'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--gpu', default='nvidia_h200'); parser.add_argument('--account', default='mlprojects')
    parser.add_argument('--partition', default='gpu'); parser.add_argument('--parallel', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2); parser.add_argument('--poll-seconds', type=int, default=60)
    args = parser.parse_args()
    if args.parallel < 1 or args.poll_seconds < 5: parser.error('Require positive parallelism and >=5 second polls.')
    for name in ('protocol', 'plan', 'run', 'checkpoints', 'repo'): setattr(args, name, getattr(args, name).resolve())
    args.python = args.python.expanduser().absolute()  # Preserve the virtualenv executable symlink.
    monitor(args)
