"""Compare future sweep windows on the exact same recorded dynamic cases."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo


def worker(family,cases,cpu,source,output,motion,gate,starts):
    os.sched_setaffinity(0,{cpu})
    import torch
    torch.set_num_threads(1)
    from rl_risk_sac.risk.dynamic_probe import ProbeRunner,reset_recorded_case,execute
    from rl_risk_sac.envs.thesis_scene_replay import export_dynamic_branch,import_static_branch
    runner=ProbeRunner(motion,gate,f'configs/experiments/paper_s2_target_{family}_probe.yaml')
    path=Path(output)/f'{family}_{cases[0]["seed"]}.partial.jsonl'
    try:
        with path.open('x') as stream:
            for count,case in enumerate(cases,1):
                reset_recorded_case(runner,case,manifest_path=Path(source)/'manifest.json')
                packet=export_dynamic_branch(runner.env)
                row=dict(family=family,seed=case['seed'],windows={})
                for start in starts:
                    env=runner.env
                    import_static_branch(env,packet)
                    env.set_prediction_window(start)
                    observation,info,*_=env._observe()
                    result,_=execute(env,runner.policy,runner.gate,runner.reward,observation,info)
                    collision_time=result['first_dynamic_collision_s']
                    # A contact at an action's last substep belongs to that
                    # action, rather than to the next action's omitted prefix.
                    phase=None if collision_time is None else ((collision_time-1e-9)%env.control_dt)+1e-9
                    result.update(window_start_s=start,window_end_s=float(env.dynamic_prediction_times[-1]),
                        first_dynamic_collision_action_phase_s=phase,
                        contact_in_omitted_prefix=bool(phase is not None and phase<start))
                    row['windows'][str(start)]=result
                original=case['dynamic'];baseline=row['windows']['0.0']
                row['baseline_matches_previous']=all(baseline[k]==original[k] for k in ['success','collision','steps','switches'])
                stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
                if count%5==0:
                    print(f'[windows] {family} chunk={cases[0]["seed"]} completed={count}/{len(cases)}',flush=True)
        return str(path)
    finally:
        runner.close()


def summarize(rows,starts):
    result=dict(cases=len(rows),baseline_matches_previous=sum(r['baseline_matches_previous'] for r in rows),windows={})
    for start in starts:
        key=str(start);success=sum(r['windows'][key]['success'] for r in rows)
        result['windows'][key]=dict(successes=success,success_rate=success/len(rows) if rows else None,
            collisions=sum(r['windows'][key]['collision'] for r in rows),
            dynamic_collisions=sum(r['windows'][key]['dynamic_collision'] for r in rows),
            joint_limits=sum(r['windows'][key]['joint_limit'] for r in rows),
            rescued_vs_full=sum(not r['windows']['0.0']['success'] and r['windows'][key]['success'] for r in rows),
            lost_vs_full=sum(r['windows']['0.0']['success'] and not r['windows'][key]['success'] for r in rows),
            collisions_in_omitted_prefix=sum(r['windows'][key]['contact_in_omitted_prefix'] for r in rows))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',type=Path,default=Path('outputs/evaluations/s2_target_dynamic_probe_200_20261207_181929'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,default=Path('outputs/base_models/s2_target_linear_structure_mix_rl_gate/scene_reference/motion_policy.pt'))
    parser.add_argument('--rl-gate-checkpoint',type=Path,default=Path('outputs/base_models/s2_target_linear_structure_mix_rl_gate/scene_reference/rl_gate.pt'))
    parser.add_argument('--window-starts',type=float,nargs='+',default=[0.,.1,.2])
    parser.add_argument('--workers',type=int,default=20)
    parser.add_argument('--max-cases-per-family',type=int,help='Optional smoke-check limit; formal comparison uses every accepted case.')
    args=parser.parse_args()
    starts=sorted(set(args.window_starts))
    if not starts or starts[0]!=0 or args.workers<1:
        parser.error('include the zero-start baseline and use positive workers')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    families=['clutter','frame','front_shelf','top_box','multi_shelf']
    source_cases={}
    for family in families:
        rows=[json.loads(line) for line in (args.source_dir/f'{family}_episodes.jsonl').open()]
        source_cases[family]=[r for r in rows if r['status']=='accepted'][:args.max_cases_per_family]
    count=sum(map(len,source_cases.values()))
    if not count:
        parser.error('no accepted source cases')
    cpus=sorted(os.sched_getaffinity(0));chunks=max(1,args.workers//len(families))
    jobs=[]
    for family,cases in source_cases.items():
        for i in range(min(chunks,len(cases))):
            jobs.append((family,cases[i::chunks],cpus[len(jobs)%len(cpus)]))
    source_files=[args.source_dir/f'{f}_episodes.jsonl' for f in families]
    manifest=dict(started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),source=str(args.source_dir.resolve()),
        cases=count,window_starts_s=starts,end='the unchanged LSTM checkpoint last timestamp (~0.416667s)',
        boundary='linear interpolation of current and LSTM predicted positions; retain later knots',
        all_weights_frozen=True,margin_m=.005,physical_geometry_unchanged=True,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
        source_manifest_sha256=hashlib.sha256((args.source_dir/'manifest.json').read_bytes()).hexdigest())
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=min(args.workers,len(jobs)),mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(worker,family,cases,cpu,str(args.source_dir),str(args.output_dir),
            str(args.checkpoint),str(args.rl_gate_checkpoint),starts) for family,cases,cpu in jobs]
        for future in as_completed(futures):
            print('[windows] finished '+future.result(),flush=True)
    by_family={};all_rows=[]
    for family in families:
        rows=[]
        for path in args.output_dir.glob(f'{family}_*.partial.jsonl'):
            rows.extend(json.loads(line) for line in path.open())
        rows.sort(key=lambda r:r['seed'])
        assert len(rows)==len(source_cases[family]) and len({r['seed'] for r in rows})==len(rows)
        (args.output_dir/f'{family}_episodes.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        by_family[family]=summarize(rows,starts);all_rows.extend(rows)
    summary=dict(overall=summarize(all_rows,starts),by_family=by_family)
    (args.output_dir/'results_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    manifest.update(finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),elapsed_s=time.monotonic()-started)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
