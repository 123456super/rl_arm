"""Regression for Experiment A failing on the first completed episode."""
import csv
import importlib.util
import io
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('episode_log_trainer', ROOT/'scripts/core/train_thesis_ppo.py')
TRAINER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRAINER)


@pytest.mark.parametrize('process_gap', [None, .05, .029, -.01])
def test_completed_episode_schema_preserves_process_metrics(process_gap):
    row = TRAINER.episode_stats(dict(reference_point_distances=[.1, .1, .1],
        orientation_error_norm=.02, goal_error_norm=.1))
    row.update(length=100, process_envelope_minimum_m=process_gap,
        endpoint_envelope_minimum_m=.05,
        process_envelope_violating_decisions=3,
        process_envelope_below_margin_duration_s=.25)
    # Finish the accumulators exactly as the episode-completion branch does.
    for key in ('joint_jerk_rms_rad_s3', 'commanded_joint_jerk_rms_rad_s3'):
        row[key] = float(np.sqrt(row.pop(f'{key}_square_sum') / row['length']))
    for key in ('joint_velocity_limiter_fraction', 'joint_acceleration_limiter_fraction',
                'tcp_velocity_limiter_fraction', 'joint_position_clip_fraction'):
        row[key] = row.pop(f'{key}_sum') / row['length']
    row.update(episode=1, step=3001600, run_step=1600, scene='static',
        terminal_collision=0, timeout=1, termination_reason='timeout',
        final_position_m=.01, final_orientation_rad=.02, final_reference_error=.02)
    fields = TRAINER.episode_csv_fields()
    assert len(fields) == len(set(fields))
    assert set(row) == set(fields)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerow(row)
    stream.seek(0)
    loaded = next(csv.DictReader(stream))
    assert loaded['process_envelope_minimum_m'] == ('' if process_gap is None else str(process_gap))
    assert loaded['process_envelope_violating_decisions'] == '3'
    assert loaded['process_envelope_below_margin_duration_s'] == '0.25'
    assert loaded['endpoint_envelope_minimum_m'] == '0.05'
    with pytest.raises(ValueError, match='not in fieldnames'):
        writer.writerow({**row, 'unexpected_field': 1})
