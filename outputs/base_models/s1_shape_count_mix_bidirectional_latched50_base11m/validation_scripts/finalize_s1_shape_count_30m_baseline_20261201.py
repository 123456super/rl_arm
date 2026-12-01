"""Archive the reviewed 30M experiment baseline with its comparison evidence."""
from pathlib import Path
from datetime import datetime
import json
import shutil
import hashlib

ROOT=Path(__file__).resolve().parents[2]
CANDIDATE=ROOT/'outputs/base_models/s1_shape_count_mix_30m_candidate_bidirectional_latched50_base11m'
FINAL=ROOT/'outputs/base_models/s1_shape_count_mix_bidirectional_latched50_base11m'
REFERENCE=ROOT/'outputs/base_models/s1_shape_generalization_bidirectional_latched50_base11m'

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    for line in (CANDIDATE/'manifest.sha256').read_text().splitlines():
        expected,name=line.split('  ',1)
        assert digest(CANDIDATE/name)==expected,name
    retention=json.loads((CANDIDATE/'evaluations/retention_counts_1to4/retention_summary.json').read_text())
    assert set(retention['groups'])=={'1','2','3','4'}
    for group in retention['groups'].values():
        assert group['20m']['episodes']==group['30m']['episodes']==1000
        assert not any(group['scene_field_mismatch'].values())
    shutil.copytree(CANDIDATE,FINAL)
    (FINAL/'s1_candidate.pt').rename(FINAL/'s1_baseline.pt')
    for name in ['evaluate.sh','visualize.sh']:
        path=FINAL/name
        path.write_text(path.read_text().replace('s1_candidate.pt','s1_baseline.pt')
                        .replace('30M candidate','30M baseline')
                        .replace('s1_shape_count_30m_candidate_recheck_','s1_shape_count_30m_baseline_recheck_'))
        path.chmod(0o755)
    wrapper=(REFERENCE/'evaluate_fixed_counts.sh').read_text().replace('s1_five_baseline_fixed_counts_',
                                                                     's1_shape_count_30m_baseline_fixed_counts_')
    (FINAL/'evaluate_fixed_counts.sh').write_text(wrapper)
    (FINAL/'evaluate_fixed_counts.sh').chmod(0o755)
    old_fixed=ROOT/'outputs/base_models/s1_five_obb_bidirectional_latched50_base11m/evaluations/fixed_counts'
    old_dest=FINAL/'evaluations/reference_20m/fixed_counts_1to4'
    old_dest.mkdir(parents=True)
    for count in [1,2,3,4]:
        for suffix in ['json','csv']:
            name=f'count_{count}_seed41001_1000.{suffix}'
            shutil.copy2(old_fixed/name,old_dest/name)
    shutil.copytree(REFERENCE/'evaluations/expanded_1000_each',FINAL/'evaluations/reference_20m/fixed5_shapes_1000_each')
    review=json.loads((FINAL/'evaluations/handoff_review/findings.json').read_text())
    review['decision']='Both cases reviewed. Fixed-count retention testing is complete. The unchanged 30M weights and original deployment control are selected as the experiment baseline, with these documented collision limitations.'
    (FINAL/'evaluations/handoff_review/findings.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n')
    info=json.loads((FINAL/'model_info.json').read_text())
    info.update(status='baseline_archive_verification_pending',checkpoint='s1_baseline.pt',
                role='S1 3000万步障碍物形状与数量混合训练实验基线',
                reviewed_at=datetime.now().astimezone().isoformat(),
                source_candidate=str(CANDIDATE),reference_20m_checkpoint_sha256=digest(REFERENCE/'s1_baseline.pt'),
                evaluation_episodes=11000,execution_uses_project_source=True,
                deployment_policy='evaluation_policy.json',
                coverage={'counts_1to4':'box only, 1000 episodes per count, seeds 41001-42000',
                          'count_5':'seven shape groups, 1000 each, seeds 51001-52000'},
                limitations=['The goal-only 50 mm permanent Base handoff overrides clearance attenuation after latching; two post-handoff wrist/sphere contact cases reproduced.',
                             'Counts 1-4 mixed-shape performance has not been evaluated as separate cohorts.',
                             'The convex-polyhedron holdout uses three discrete families and an 81-mesh catalogue.'],
                pending=['verify archived entry points and checkpoint loading'])
    (FINAL/'model_info.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    (FINAL/'README.txt').write_text(
        'S1 障碍物形状与数量混合训练实验基线（3000万步，冻结Base为1100万步）。\n'
        's1_baseline.pt：完整PPO检查点，包含冻结Base，训练来源和权重哈希见model_info.json。\n'
        '训练形状：长方体、圆柱、球、胶囊。椭球和凸多面体保留为未见形状。\n'
        '训练数量1–5的概率：5%、10%、20%、25%、40%。20%回合纯长方体。\n'
        'evaluate.sh、visualize.sh 默认使用本模型、内置Base和双向融合+50 mm永久锁定Base的原控制机制。\n'
        'evaluate_fixed_counts.sh 可按固定数量1–5复现长方体评估；脚本使用项目当前源代码。\n'
        'implementation 是归档时的评估实现快照，validation_scripts 是复核脚本快照。\n\n'
        '定版依据：\n'
        '1–4个长方体各1000回合，安全最终达标3822/4000→3861/4000，碰撞101→70。\n'
        '5个障碍物七形状组各1000回合，安全最终达标6489/7000→6556/7000，碰撞308→220。\n'
        '所有比例以最终位置≤5 mm、姿态≤0.05 rad和整回合无碰撞为安全达标口径。\n'
        '新评估、2000万步对照证据和两个碰撞案例复核均在evaluations内。\n\n'
        '已知局限：50 mm切换只依据目标距离，锁定后不因预测间隙恶化降低Base权重。\n'
        '两个切换后碰撞案例已确认是真实wrist_1_link与球接触；本次保留原控制机制。\n'
        '1–4个障碍物的独立保持测试仅覆盖长方体。\n'
        '凸多面体测试覆盖三个离散族共81个网格，不代表任意凸多面体。\n')
    assert digest(FINAL/'s1_baseline.pt')==info['checkpoint_sha256']
    print(FINAL)

if __name__=='__main__':
    main()
