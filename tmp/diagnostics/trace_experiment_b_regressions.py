"""Read-only frozen replays for paired safety and precision regressions."""
import argparse
from pathlib import Path

import evaluate_experiment_b as experiment

SEEDS = [41054, 41322, 41395, 41404, 41691, 51088, 51109, 51261,
         51290, 51987, 41043, 41837, 51515, 51751, 51404, 41275]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('control', 'rehearsal'), required=True)
    args = parser.parse_args()
    experiment.FIXED = SEEDS
    experiment.OUT = experiment.OUT / 'regression_traces'
    experiment.OUT.mkdir(parents=True, exist_ok=True)
    experiment.fixed_trace(args.model)


if __name__ == '__main__':
    main()
