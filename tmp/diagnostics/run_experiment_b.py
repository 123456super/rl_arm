"""Run the two predeclared training arms sequentially, never overwrite runs."""
from pathlib import Path
import json
import os
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
PYTHON='/home/c211/anaconda3/envs/rl/bin/python'
SOURCE=ROOT/'outputs/ppo/s1_single_obb_margin30_process_A_finetune2m_from3m_logfix_seed11001/checkpoints/step_4347584.pt'
ARMS=[('control','paper_s1_margin30_process_hard_rehearsal_control.yaml'),
      ('rehearsal','paper_s1_margin30_process_hard_rehearsal_probe.yaml')]


def main():
    records=[]
    for arm,_ in ARMS:
        name=f's1_margin30_process_B_{arm}200k_from4347584_seed11001'
        for path in [ROOT/'outputs/ppo'/name,ROOT/'outputs/ppo'/f'{name}.train.log']:
            if path.exists():raise FileExistsError(path)
    environment=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    for arm,config in ARMS:
        name=f's1_margin30_process_B_{arm}200k_from4347584_seed11001'
        command=[PYTHON,'-u','scripts/core/train_thesis_ppo.py','--config',f'configs/experiments/{config}',
                 '--stage','s1','--resume',str(SOURCE),'--steps','200704','--num-envs','16',
                 '--rollout-length','256','--seed','11001','--run-name',name]
        stamp=lambda:datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
        print(stamp(),'START',arm,command,flush=True)
        with (ROOT/'outputs/ppo'/f'{name}.train.log').open('x',encoding='utf-8') as log:
            process=subprocess.Popen(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
            print('TRAINER_PID',process.pid,flush=True)
            code=process.wait()
        records.append(dict(arm=arm,returncode=code,finished=stamp(),run=name))
        print(stamp(),'FINISHED',arm,'returncode',code,flush=True)
        if code:raise SystemExit(code)
    output=ROOT/'outputs/ppo/experiment_b_hard_rehearsal_training_completed.json'
    with output.open('x',encoding='utf-8') as stream:json.dump(records,stream,indent=2)


if __name__=='__main__':main()
