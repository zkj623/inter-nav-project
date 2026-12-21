"""Reproduce the two S01 trials with the archived phase 2 scripts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
G = HERE.parent
SRC = HERE / 'snapshot'
sys.path.insert(0, str(G))
from run_v1_test import MODEL, RSI, RUNTIME, check_inputs, read

def check_file(path, digest):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    if h.hexdigest() != digest:
        raise ValueError(f'Input differs from recorded version: {path}')

def invoke(script, cwd, env, *args, log=None):
    command = [sys.executable, '-u', str(script), *map(str, args)]
    print(script.name, log or '', flush=True)
    if log is None:
        subprocess.run(command, cwd=cwd, env=env, check=True)
    else:
        with log.open('x') as output:
            subprocess.run(command, cwd=cwd, env=env, check=True,
                           stdout=output, stderr=subprocess.STDOUT)

def evaluate(folder, runtime):
    env = dict(os.environ, E=str(SRC / 'evaluator.py'), Y=str(runtime))
    invoke(SRC / 'evaluate_runs.py', folder, env)
    return [read(folder / name / 'evaluation.json') for name in ('S01-T10', 'S01-T08/trial1')]

def verify_evidence():
    # Never write into the recorded evidence.
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / 'review'
        shutil.copytree(HERE / 'evidence', work)
        for name in ('S01-T10', 'S01-T08/trial1'):
            (work / name / 'evaluation.json').unlink()
        reports = evaluate(work, G.parent / 'basket_test')
        for name, report in zip(('S01-T10', 'S01-T08/trial1'), reports):
            if report != read(HERE / 'evidence' / name / 'evaluation.json'):
                raise ValueError(f'Evaluation changed for {name}')

def stage_scripts(staging):
    # boot.py reads trial1 before it checks for the next trial. No second run.
    for name in ('trial1', 'grasp1', 'carry1', 'depart1'):
        shutil.copyfile(SRC / (name + '.py'), staging / (name + '.py'))
    (staging / 'finish').touch()
    # Neither fallback was part of the successful trial. Fail promptly if requested.
    for name in ('fallback1', 'retry1'):
        (staging / (name + '.py')).write_text(
            f'raise RuntimeError("No recorded {name} policy")\n')

def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('G2_'):
            env.pop(k)
    env.update(OPENBLAS_NUM_THREADS='1', G=str(G), G2_GPU=str(args.gpu),
               G2_ACCEPT_ROOT=str(args.rsi), G2_MODEL_ROOT=str(args.model),
               G2_SCENE_RUNTIME=str(args.runtime / 'S01'), G2_TASK_ID='S01-T08',
               G2_STANDBY_CONFIG=str(G / 'standby_preparation_config.json'),
               G2_RECORD='0', PYTHONPATH=os.pathsep.join(map(str, (G, args.rsi))),
               CUDA_VISIBLE_DEVICES=','.join(map(str, range(args.gpu + 1))))
    invoke(G / 'run_v1_test.py', out, env, 'S01-T10', '--out', out / 'S01-T10',
           '--gpu', args.gpu, '--model', args.model, '--runtime', args.runtime,
           '--rsi', args.rsi, log=out / 'control.log')
    trial = out / 'S01-T08'
    trial.mkdir()
    env['G2_OUT'] = str(trial)
    invoke(G / 'prepare_g2_runtime.py', out, env, log=trial / 'prepare.log')
    if read(trial / 'task.json')['id'] != 'S01-T08':
        raise RuntimeError('Unexpected prepared task')
    with tempfile.TemporaryDirectory() as tmp:
        stage_scripts(Path(tmp))
        env['H'] = tmp
        invoke(SRC / 'boot.py', out, env, log=out / 'interact.log')
    log = (out / 'interact.log').read_text(errors='replace')
    if 'Traceback (most recent call last)' in log or 'DONE 1' not in log or 'GOAL 10 ' not in log:
        raise RuntimeError(f'Interaction incomplete. See {out / "interact.log"}')
    invoke(SRC / 'contacts_audit.py', out, env, 'S01-T08/trial1')
    reports = evaluate(out, args.runtime)
    if not all(r['success'] for r in reports):
        raise RuntimeError('Stop test failed. Check evaluation.json for each episode.')
    print('Both stop tests passed. Inspect S01-T08/trial1/contact-summary.json separately.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--verify', action='store_true', help='Evaluate saved trajectories without Isaac')
    mode.add_argument('--check', action='store_true', help='Also verify server assets without simulation')
    mode.add_argument('--out', type=Path, help='Run both tasks in a new output directory')
    parser.add_argument('--gpu', type=int, choices=range(5), default=2)
    parser.add_argument('--runtime', type=Path, default=RUNTIME)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--rsi', type=Path, default=RSI)
    args = parser.parse_args()
    pins = read(HERE / 'snapshot.json')
    for name, digest in pins['files'].items():
        check_file(HERE / name, digest)
    verify_evidence()
    if not args.verify:
        args.model, args.rsi, args.runtime = args.model.resolve(), args.rsi.resolve(), args.runtime.resolve()
        for name, digest in pins['model'].items():
            check_file(args.model / name, digest)
        check_inputs(args.runtime / 'S01', args.model, args.rsi)
        if read(args.runtime / 'manifest.json') != read(G.parent / 'basket_test/manifest.json'):
            parser.error('Expected the v1-test basket manifest')
        print('S01 input checks passed.')
    if args.out:
        run(args)
