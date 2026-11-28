"""Adopt the in-flight evaluation and start remaining independent jobs.

The old sequential scheduler must be stopped first, NOT its evaluator.
CPU affinity is the only override. Result files and seeds remain unchanged.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import time

from evaluate_experiment_b import OUT, ROOT, PYTHON, MODELS, stamp, final_comparison, read_episodes, save_new

ADOPTED_PID = 1193553
CPU_GROUPS = {
    'control': [2, 8, 14, 20, 3, 9, 15, 21],
    'rehearsal': [4, 10, 16, 22, 5, 11, 17, 23],
}


def process_identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except FileNotFoundError:
        return None


def validate_result(model, seed):
    path = OUT / f'{model}_seed{seed}_1000_full.json'
    data = json.loads(path.read_text())
    if (data['episodes'] != 1000 or data['seed_base'] != seed
        or data['residual_handoff_mode'] != 'full'
        or data['checkpoint'] != str(MODELS[model])):
        raise ValueError(f'evaluation metadata mismatch: {path}')
    rows = read_episodes(path.with_suffix('.csv'))
    if set(rows) != set(range(seed, seed + 1000)):
        raise ValueError(f'incomplete seed range: {path}')


def write_status(jobs):
    status = dict(status='running', mode='parallel', updated=stamp(), jobs=jobs)
    tmp = OUT / 'status.parallel.tmp'
    tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(OUT / 'status.json')


def main():
    validate_result('control', 41001)
    adopted_command = Path(f'/proc/{ADOPTED_PID}/cmdline').read_bytes()
    if b'rehearsal_seed41001_1000_full.json' not in adopted_command:
        raise RuntimeError('adopted PID is not the expected evaluator')
    identity = process_identity(ADOPTED_PID)
    if identity is None:
        raise RuntimeError('expected in-flight evaluator is no longer running; inspect outputs before restarting')
    available = set(os.sched_getaffinity(0))
    current_cpus = {0, 6, 12, 18, 1, 7, 13, 19}
    groups = list(CPU_GROUPS.values())
    assert not current_cpus.intersection(groups[0]) and not current_cpus.intersection(groups[1])
    assert not set(groups[0]).intersection(groups[1])
    assert set(sum(groups, [])).issubset(available)
    # Verify no hyperthread sibling is accidentally shared between groups.
    core_keys = lambda cpus: {(Path(f'/sys/devices/system/cpu/cpu{c}/topology/physical_package_id').read_text().strip(),
                              Path(f'/sys/devices/system/cpu/cpu{c}/topology/core_id').read_text().strip()) for c in cpus}
    assert not core_keys(current_cpus).intersection(core_keys(groups[0]) | core_keys(groups[1]))
    assert not core_keys(groups[0]).intersection(core_keys(groups[1]))
    jobs = {'control_seed41001_1000': dict(status='completed', result_validated=True),
            'rehearsal_seed41001_1000': dict(status='running', pid=ADOPTED_PID, adopted=True, cpu_ids=sorted(current_cpus))}
    save_new(OUT / 'parallel_manifest.json', dict(started=stamp(), preserved_evaluator_pid=ADOPTED_PID,
             worker_cpu_groups=CPU_GROUPS, reason='User requested concurrent evaluation; no physics/policy/reward overrides.'))
    processes, logs = {}, []
    environment = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for model, cpus in CPU_GROUPS.items():
        name = f'{model}_seed51001_1000'
        for suffix in ('.json', '.csv'):
            output = OUT / f'{model}_seed51001_1000_full{suffix}'
            if output.exists():
                raise FileExistsError(output)
        command = [PYTHON, '-u', 'scripts/core/evaluate_thesis_ppo.py', '--checkpoint', str(MODELS[model]),
                   '--episodes', '1000', '--num-envs', '8', '--seed', '51001', '--stage', 's1',
                   '--scene', 'static', '--device', 'cuda:0', '--residual-handoff-mode', 'full',
                   '--cpu-ids', *map(str, cpus), '--output', str(OUT / f'{model}_seed51001_1000_full.json')]
        log = (OUT / f'{name}.log').open('x', encoding='utf-8')
        logs.append(log)
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
        processes[name] = (process, model)
        jobs[name] = dict(status='running', pid=process.pid, cpu_ids=cpus, command=command)
        print(stamp(), 'START', name, 'PID', process.pid, 'CPU_IDS', cpus, flush=True)
    write_status(jobs)
    try:
        while any(job['status'] == 'running' for job in jobs.values()):
            name = 'rehearsal_seed41001_1000'
            if jobs[name]['status'] == 'running' and process_identity(ADOPTED_PID) != identity:
                try:
                    validate_result('rehearsal', 41001)
                    jobs[name].update(status='completed', result_validated=True,
                                      exit_status='unavailable for adopted process; complete outputs validated')
                except Exception as error:
                    jobs[name].update(status='failed', error=repr(error))
                print(stamp(), name, jobs[name]['status'], flush=True)
            for name, (process, model) in processes.items():
                if jobs[name]['status'] != 'running':
                    continue
                code = process.poll()
                if code is None:
                    continue
                try:
                    if code:
                        raise RuntimeError(f'evaluator exited with code {code}')
                    validate_result(model, 51001)
                    jobs[name].update(status='completed', returncode=code, result_validated=True)
                except Exception as error:
                    jobs[name].update(status='failed', returncode=code, error=repr(error))
                print(stamp(), name, jobs[name]['status'], flush=True)
            write_status(jobs)
            print(stamp(), 'HEARTBEAT', {name: job['status'] for name, job in jobs.items()}, flush=True)
            if any(job['status'] == 'running' for job in jobs.values()):
                time.sleep(30)
        if any(job['status'] != 'completed' for job in jobs.values()):
            (OUT / 'status.json').write_text(json.dumps(dict(status='failed', mode='parallel', jobs=jobs), indent=2))
            raise SystemExit(1)
        final_comparison()
        (OUT / 'status.json').write_text(json.dumps(dict(status='completed', mode='parallel', jobs=jobs,
                        finished=stamp(), comparison=str(OUT / 'comparison.json')), indent=2))
        print(stamp(), 'ALL_EVALUATIONS_COMPLETED', flush=True)
    finally:
        for log in logs:
            log.close()


if __name__ == '__main__':
    main()
