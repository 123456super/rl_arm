"""Frozen static-system transfer to one relevant moving obstacle per scene."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from dataclasses import asdict
from datetime import datetime
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import traceback
from zoneinfo import ZoneInfo


def worker(family, seeds, cpu, directory, motion, gate):
    os.sched_setaffinity(0,{cpu})
    import torch
    torch.set_num_threads(1)
    from rl_risk_sac.risk.dynamic_probe import ProbeRunner
    runner=ProbeRunner(motion,gate,f'configs/experiments/paper_s2_target_{family}_probe.yaml')
    path=Path(directory)/f'{family}_{seeds[0]}.partial.jsonl'
    started=time.monotonic()
    try:
        with path.open('x') as f:
            for count,seed in enumerate(seeds,1):
                try:
                    row=runner.run(seed)
                except Exception:
                    row=dict(seed=seed,status='error',error=traceback.format_exc())
                row['family']=family
                f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
                if count%10==0:
                    print(f'[probe] {family} chunk={seeds[0]} completed={count}/{len(seeds)} elapsed_s={time.monotonic()-started:.1f}',flush=True)
        return dict(family=family,path=str(path),contract=runner.contract)
    finally:
        runner.close()


def summarize(rows):
    accepted=[r for r in rows if r['status']=='accepted']
    diagnosed=[r for r in accepted if not r['dynamic']['success']]
    return dict(requested_static_seeds=len(rows),status_counts=dict(Counter(r['status'] for r in rows)),
        static_success_count=sum(bool(r.get('static',{}).get('success')) for r in rows),
        accepted_dynamic_cases=len(accepted),
        dynamic_success_count=sum(r['dynamic']['success'] for r in accepted),
        dynamic_success_rate=(sum(r['dynamic']['success'] for r in accepted)/len(accepted) if accepted else None),
        dynamic_collision_count=sum(r['dynamic']['collision'] for r in accepted),
        moving_object_collision_count=sum(r['dynamic']['dynamic_collision'] for r in accepted),
        diagnosed_lstm_failures=len(diagnosed),
        oracle_rescued_failures=sum(r['oracle']['success'] for r in diagnosed),
        current_geometry_rescued_failures=sum(r['current']['success'] for r in diagnosed),
        interpretation='Dynamic rate is conditional on a successful static baseline and a verified timed contact under unchanged reference actions; rejected cases are reported, not resampled.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=Path('outputs/base_models/s2_target_linear_structure_mix_rl_gate/scene_reference/motion_policy.pt'))
    parser.add_argument('--rl-gate-checkpoint',type=Path,default=Path('outputs/base_models/s2_target_linear_structure_mix_rl_gate/scene_reference/rl_gate.pt'))
    parser.add_argument('--families',nargs='+',choices=['clutter','frame','front_shelf','top_box','multi_shelf'],default=['clutter','frame','front_shelf','top_box','multi_shelf'])
    parser.add_argument('--episodes',type=int,default=200,help='Fixed static seeds per family; not a resampled accepted-case count.')
    parser.add_argument('--seed',type=int,default=41001)
    parser.add_argument('--workers',type=int,default=20)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    if args.episodes<1 or args.workers<1:
        parser.error('episodes and workers must be positive')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    from rl_risk_sac.risk.dynamic_probe import ProbeSettings
    manifest=dict(started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        checkpoint=str(args.checkpoint.resolve()),gate=str(args.rl_gate_checkpoint.resolve()),
        episodes_per_family=args.episodes,seed=args.seed,families=args.families,
        settings=asdict(ProbeSettings()),all_policy_weights_frozen=True,
        oracle_and_current_geometry_only_on_lstm_failures=True)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    cpus=sorted(os.sched_getaffinity(0))
    # Fill physical cores before their hyperthreads on the current 24-core host.
    chunks_per_family=max(1,args.workers//len(args.families))
    tasks=[]
    for family in args.families:
        for offset in range(min(chunks_per_family,args.episodes)):
            seeds=list(range(args.seed+offset,args.seed+args.episodes,chunks_per_family))
            tasks.append((family,seeds,cpus[len(tasks)%len(cpus)]))
    started=time.monotonic()
    contracts={}
    with ProcessPoolExecutor(max_workers=min(args.workers,len(tasks)),mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(worker,family,seeds,cpu,str(args.output_dir),str(args.checkpoint),str(args.rl_gate_checkpoint)) for family,seeds,cpu in tasks]
        for future in as_completed(futures):
            result=future.result()
            contracts[result['family']]=result['contract']
            print('[probe] finished chunk '+result['path'],flush=True)
    groups={}
    for family in args.families:
        rows=[]
        for path in args.output_dir.glob(f'{family}_*.partial.jsonl'):
            rows.extend(json.loads(line) for line in path.open())
        rows.sort(key=lambda r:r['seed'])
        assert len(rows)==args.episodes and len({r['seed'] for r in rows})==args.episodes
        (args.output_dir/f'{family}_episodes.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        groups[family]=summarize(rows)
    manifest.update(finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),elapsed_s=time.monotonic()-started,contracts=contracts)
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    (args.output_dir/'results_summary.json').write_text(json.dumps(groups,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(groups,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
