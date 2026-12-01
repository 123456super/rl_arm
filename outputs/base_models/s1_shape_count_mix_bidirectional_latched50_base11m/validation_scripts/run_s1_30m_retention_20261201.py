"""Run the four retention cohorts and compare with the archived 20M evaluation."""
from pathlib import Path
from datetime import datetime
import csv
import json
import os
import hashlib
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'outputs/base_models/s1_shape_count_mix_30m_candidate_bidirectional_latched50_base11m'
REFERENCE = ROOT / 'outputs/base_models/s1_five_obb_bidirectional_latched50_base11m/evaluations/fixed_counts'

def archive_results(output):
    archived = PACKAGE / 'evaluations/retention_counts_1to4'
    archived.mkdir()
    for path in output.iterdir():
        if path.is_file() and path.name != 'runner.log':
            shutil.copy2(path, archived / path.name)
    info = json.loads((PACKAGE / 'model_info.json').read_text())
    info['status'] = 'candidate_evaluation_complete_pending_final_review'
    info['retention_evidence'] = 'evaluations/retention_counts_1to4/retention_summary.json'
    info['pending'] = ['review fixed-count comparison and decide final baseline designation']
    (PACKAGE / 'model_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n')
    readme = (PACKAGE / 'README.txt').read_text()
    readme += '\n保持测试已全部完成，详见 evaluations/retention_counts_1to4/retention_summary.json。尚待综合定版。\n'
    (PACKAGE / 'README.txt').write_text(readme)
    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    (PACKAGE / 'manifest.sha256').write_text(''.join(
        f'{digest(path)}  {path.relative_to(PACKAGE)}\n'
        for path in sorted(PACKAGE.rglob('*')) if path.is_file() and path.name != 'manifest.sha256'))

def main():
    output = Path(sys.argv[1]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'run_state.json').exists():
        raise FileExistsError(output / 'run_state.json')
    state = {'status':'running', 'started_at':datetime.now().astimezone().isoformat(),
             'pid':os.getpid(), 'episodes_each':1000, 'shape':'box', 'counts':[1,2,3,4],
             'checkpoint':str(PACKAGE/'s1_candidate.pt'), 'seed_start':41001,
             'seed_end':42000, 'num_envs':16, 'completed':[]}
    def save():
        temp = output / 'run_state.tmp'
        temp.write_text(json.dumps(state, ensure_ascii=False, indent=2)+'\n')
        temp.replace(output/'run_state.json')
    save()
    try:
        comparisons = {}
        for count in [1,2,3,4]:
            name = f'count_{count}_seed41001_1000'
            state['active_count'] = count
            save()
            cmd = ['bash', str(PACKAGE/'evaluate.sh'), '--config', str(PACKAGE/f'configs/count_{count}.yaml'),
                   '--static-obstacle-shape','box','--episodes','1000','--num-envs','16',
                   '--seed','41001','--output',str(output/f'{name}.json')]
            print(f'[{datetime.now().astimezone().isoformat()}] count={count} started',flush=True)
            with (output/f'{name}.log').open('x') as log:
                subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            cohorts = []
            rows_by_version = []
            for parent in [REFERENCE, output]:
                report = json.loads((parent/f'{name}.json').read_text())
                rows = list(csv.DictReader((parent/f'{name}.csv').open()))
                assert len(rows)==1000 and all(int(r['obstacle_count'])==count for r in rows)
                assert sorted(int(r['seed']) for r in rows)==list(range(41001,42001))
                assert report['checkpoint_step']==(20000000 if parent==REFERENCE else 30000000)
                assert report['residual_handoff_mode']=='bidirectional_latched'
                assert report['residual_cutoff_position_m']==.05
                hit=lambda r:r['collision'].lower() in {'true','1'}
                pose=lambda r:float(r['final_position_m'])<=.005 and float(r['final_orientation_rad'])<=.05
                cohorts.append({'episodes':len(rows),'safe_final':sum(pose(r) and not hit(r) for r in rows),
                                'final_pose':sum(pose(r) for r in rows),'collision':sum(hit(r) for r in rows),
                                'source':str(parent/f'{name}.json')})
                rows_by_version.append({r['seed']:r for r in rows})
            cols=['initial_position_m','initial_orientation_rad','obstacle_layout','grounded_obstacle_count',
                  'suspended_obstacle_count','path_relevant_obstacle_count','direct_tcp_distance_m']
            mismatch={k:sum(a[k]!=rows_by_version[1][s][k] for s,a in rows_by_version[0].items()) for k in cols}
            comparisons[str(count)]={'20m':cohorts[0],'30m':cohorts[1],
                'safe_final_delta_pp':(cohorts[1]['safe_final']-cohorts[0]['safe_final'])/10,
                'collision_delta_pp':(cohorts[1]['collision']-cohorts[0]['collision'])/10,
                'scene_field_mismatch':mismatch}
            state['completed'].append(count)
            save()
            print(json.dumps({count:comparisons[str(count)]},ensure_ascii=False),flush=True)
        summary={'status':'evaluation_complete_pending_final_review','criteria':{'position_m':.005,'orientation_rad':.05,
                 'safe_requires_no_collision':True},'groups':comparisons}
        (output/'retention_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
        state['status']='complete'
        state['finished_at']=datetime.now().astimezone().isoformat()
        state['summary']=str(output/'retention_summary.json')
        save()
        archive_results(output)
    except Exception as error:
        state['status']='failed';state['error']=repr(error);save();raise

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--archive-when-complete':
        import time
        output = Path(sys.argv[2]).resolve()
        while True:
            state = json.loads((output/'run_state.json').read_text())
            if state['status']=='failed':
                raise RuntimeError(state)
            if state['status']=='complete':
                archive_results(output)
                print('Retention evidence archived into candidate package.',flush=True)
                break
            time.sleep(30)
    else:
        main()
