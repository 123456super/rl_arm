"""Preserve the candidate and prepare the fixed-count retention evaluation."""
from pathlib import Path
import hashlib
import json
import shutil
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'outputs/ppo/s1_shape_count_mix_resume_to30m_20261130_171121'
REFERENCE = ROOT / 'outputs/base_models/s1_shape_generalization_bidirectional_latched50_base11m'
PACKAGE = ROOT / 'outputs/base_models/s1_shape_count_mix_30m_candidate_bidirectional_latched50_base11m'
EVIDENCE = ROOT / 'outputs/evaluation/s1_shape_count_30m_fixed5_20261201_131526'

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    PACKAGE.mkdir()
    shutil.copy2(SOURCE / 'checkpoints/step_30000000.pt', PACKAGE / 's1_candidate.pt')
    shutil.copy2(REFERENCE / 's0_base.pt', PACKAGE / 's0_base.pt')
    shutil.copytree(REFERENCE / 'configs', PACKAGE / 'configs')
    shutil.copy2(REFERENCE / 'evaluation_policy.json', PACKAGE / 'evaluation_policy.json')
    shutil.copytree(EVIDENCE, PACKAGE / 'evaluations/fixed5_shapes_1000_each')
    shutil.copy2(SOURCE / 'summary.json', PACKAGE / 'training_summary.json')
    shutil.copy2(ROOT / 'configs/experiments/paper_s1_shape_count_mix_resume10m.yaml', PACKAGE / 'training_config.yaml')
    wrapper = (REFERENCE / 'evaluate.sh').read_text().replace('s1_baseline.pt', 's1_candidate.pt')
    wrapper = wrapper.replace('# Reproduce the selected fixed-five-obstacle policy and embedded Base.',
                              '# Evaluate the 30M candidate using the preserved deployment control policy.')
    wrapper = wrapper.replace('s1_shape_generalization_bidirectional_latched50_base11m_recheck_',
                              's1_shape_count_30m_candidate_recheck_')
    (PACKAGE / 'evaluate.sh').write_text(wrapper)
    (PACKAGE / 'evaluate.sh').chmod(0o755)
    visual = (REFERENCE / 'visualize.sh').read_text().replace('s1_baseline.pt', 's1_candidate.pt')
    (PACKAGE / 'visualize.sh').write_text(visual)
    (PACKAGE / 'visualize.sh').chmod(0o755)
    assert digest(PACKAGE / 's1_candidate.pt') == digest(SOURCE / 'checkpoints/step_30000000.pt')
    metadata = {
        'status': 'candidate_under_validation', 'preserved_at': datetime.now().astimezone().isoformat(),
        'checkpoint': 's1_candidate.pt', 'checkpoint_sha256': digest(PACKAGE / 's1_candidate.pt'),
        'global_training_steps': 30000000, 'frozen_base_steps': 11000000,
        'base_sha256': digest(PACKAGE / 's0_base.pt'), 'source_run': str(SOURCE),
        'reference_20m_package': str(REFERENCE), 'training_shapes': ['box','cylinder','sphere','capsule'],
        'held_out_shapes': ['ellipsoid','polyhedron'],
        'fixed5_evidence': 'evaluations/fixed5_shapes_1000_each/summary.json',
        'pending': ['review sphere seed 51372 and mixed seed 51121 post-handoff collisions',
                    'fixed counts 1 through 4, box, 1000 episodes each, seeds 41001 through 42000'],
    }
    (PACKAGE / 'model_info.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
    (PACKAGE / 'README.txt').write_text(
        '3000万步形状与数量混合训练候选模型。状态：待复核，尚未定版。\n'
        's1_candidate.pt：完整PPO检查点，包含冻结Base。\n'
        'evaluate.sh / visualize.sh：保留双向融合及50 mm锁定Base控制。\n'
        '待完成：两个Base接管后碰撞案例复核，以及1–4个长方体各1000回合保持测试。\n'
        '原2000万步基线保持独立保存。\n')
    (PACKAGE / 'manifest.sha256').write_text(''.join(
        f'{digest(p)}  {p.relative_to(PACKAGE)}\n'
        for p in sorted(PACKAGE.rglob('*')) if p.is_file() and p.name != 'manifest.sha256'))
    print(json.dumps(metadata, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
