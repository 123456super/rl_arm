"""Reconcile paired evaluation, replay, and late-Base diagnostic evidence."""
import json
from pathlib import Path
import statistics

import numpy as np

from evaluate_experiment_b import OUT, ROOT, HARD, read_episodes, boolean, save_new


def main():
    report = dict(scope='Analysis only; no reward, model, or training changes.',
                  definitions=dict(pose5='position <=5mm AND orientation <=0.05rad at same decision',
                                   margin30='minimum valid envelope clearance over all physics substeps >=30mm',
                                   collision='any physical obstacle/plane/self collision in entire episode'),
                  sources={}, paired={})
    for seed in (41001, 51001):
        sources = {m: OUT / f'{m}_seed{seed}_1000_full.csv' for m in ('control', 'rehearsal')}
        data = {m: read_episodes(path) for m, path in sources.items()}
        report['sources'][seed] = {m: str(p) for m, p in sources.items()}
        a, b = data['control'], data['rehearsal']
        lost = [s for s in a if int(a[s]['first_pose5_step']) > 0 and int(b[s]['first_pose5_step']) == 0]
        gained = [s for s in a if int(a[s]['first_pose5_step']) == 0 and int(b[s]['first_pose5_step']) > 0]
        both_safe = [s for s in a if not boolean(a[s]['collision']) and not boolean(b[s]['collision'])]
        entry = dict(ever_pose5_lost=len(lost), ever_pose5_gained=len(gained),
                     loss_both_collision_free=len(set(lost) & set(both_safe)),
                     loss_both_margin30=sum(float(a[s]['process_envelope_minimum_m']) >= .03
                                           and float(b[s]['process_envelope_minimum_m']) >= .03 for s in lost),
                     final_position_worsened=sum(float(b[s]['final_position_m']) > float(a[s]['final_position_m']) for s in a),
                     models={})
        for model, rows in data.items():
            violate = [r for r in rows.values() if float(r['process_envelope_minimum_m']) < .03]
            entry['models'][model] = dict(violating_episodes=len(violate),
                mean_violation_seconds_given_violation=statistics.mean(float(r['process_envelope_below_margin_duration_s']) for r in violate),
                violating_decisions=sum(int(r['process_envelope_violating_decisions']) for r in rows.values()),
                both_safe_mean_return=statistics.mean(float(rows[s]['return']) for s in both_safe),
                both_safe_final_position_median_mm=1000 * statistics.median(float(rows[s]['final_position_m']) for s in both_safe),
                final_position_p95_mm=float(np.percentile([1000 * float(r['final_position_m']) for r in rows.values()], 95)))
        losses = sorted((float(a[s]['return']) - float(b[s]['return']) for s in a), reverse=True)
        entry['return_loss_sum'] = sum(losses)
        entry['worst5_return_loss_sum'] = sum(losses[:5])
        entry['new_collision_seeds'] = [s for s in a if not boolean(a[s]['collision']) and boolean(b[s]['collision'])]
        report['paired'][seed] = entry
    traces = {m: json.loads((OUT / f'regression_traces/{m}_fixed_traces.json').read_text())
              for m in ('control', 'rehearsal')}
    assert traces['control']['initial_observations'] == traces['rehearsal']['initial_observations']
    report['regression_replays'] = dict(initial_scenes_identical=True, seeds=traces['control']['seeds'], models={})
    for model, data in traces.items():
        report['regression_replays']['models'][model] = {}
        for seed in data['seeds']:
            rows = data['traces'][str(seed)]
            late = rows[80:]
            base, residual, action = (np.array([r[k] for r in late]) for k in ('base', 'residual', 'action'))
            cosine = np.sum(base * residual, axis=1) / np.maximum(np.linalg.norm(base, axis=1) * np.linalg.norm(residual, axis=1), 1e-12)
            first = lambda key: next((r['step'] for r in rows if r[key]), None)
            contact = next((i for i, r in enumerate(rows) if r['obstacle_collision'] or r['environment_collision'] or r['self_collision']), len(rows))
            report['regression_replays']['models'][model][seed] = dict(
                first_obstacle=first('obstacle_collision'), first_plane=first('environment_collision'), first_self=first('self_collision'),
                first_below30=next((r['step'] for r in rows if r['process_envelope_minimum_m'] < .03), None),
                contacting_decisions=sum(r['obstacle_collision'] or r['environment_collision'] or r['self_collision'] for r in rows),
                goal_reward_sum=sum(r['r_goal'] for r in rows), near_penalty_sum=sum(r['reference_near_penalty'] for r in rows),
                collision_penalty_sum=sum(r['reference_collision_penalty'] for r in rows),
                precontact_velocity_limit_max=max((r['joint_velocity_limiter_fraction'] for r in rows[:contact]), default=0),
                precontact_acceleration_limit_max=max((r['joint_acceleration_limiter_fraction'] for r in rows[:contact]), default=0),
                late=dict(base_residual_cosine_mean=float(cosine.mean()),
                          base_mean_abs_deg=float(np.rad2deg(np.abs(base).mean())),
                          residual_mean_abs_deg=float(np.rad2deg(np.abs(residual).mean())),
                          composed_mean_abs_deg=float(np.rad2deg(np.abs(action).mean())),
                          process_min_mm=1000 * min(r['process_envelope_minimum_m'] for r in late),
                          near_penalty_sum=sum(r['reference_near_penalty'] for r in late)))
    report['late_base_counterfactual'] = json.loads((OUT / 'late_base_counterfactual.json').read_text())['summary']
    run = ROOT / 'outputs/ppo/s1_margin30_process_B_rehearsal200k_from4347584_seed11001'
    report['training'] = {}
    for model in ('control', 'rehearsal'):
        run = ROOT / f'outputs/ppo/s1_margin30_process_B_{model}200k_from4347584_seed11001'
        updates = [json.loads(line) for line in (run / 'updates.jsonl').read_text().splitlines() if line]
        report['training'][model] = dict(updates=len(updates),
            actor_rejections=sum(bool(u['actor_update_rejected']) for u in updates),
            kl_min=min(u['approx_kl'] for u in updates), kl_max=max(u['approx_kl'] for u in updates))
        if model == 'rehearsal':
            report['training'][model].update({k: updates[-1][k] for k in (
                'hard_rehearsal_resets', 'ordinary_scene_resets', 'hard_rehearsal_reset_fraction', 'hard_rehearsal_seed_counts')})
    save_new(OUT / 'analysis_findings.json', report)
    print('saved', OUT / 'analysis_findings.json')


if __name__ == '__main__':
    main()
