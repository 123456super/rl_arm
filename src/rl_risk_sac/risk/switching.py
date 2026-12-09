"""Per-episode reversible gate; classify candidates separately from switching."""
from dataclasses import dataclass
import math


@dataclass
class ReversibleRiskSwitch:
    release_ratio: float = 1.
    safe_steps: int = 2
    backup: bool = False
    consecutive_safe: int = 0

    def __post_init__(self):
        if (not math.isfinite(self.release_ratio) or not 0 < self.release_ratio <= 1
                or not isinstance(self.safe_steps, int) or self.safe_steps < 1):
            raise ValueError('risk switch needs 0 < release ratio <= 1 and positive safe steps')

    def reset(self):
        self.backup = False
        self.consecutive_safe = 0

    def update(self, score, threshold):
        if (not math.isfinite(score) or not 0 <= score <= 1
                or not math.isfinite(threshold) or not 0 < threshold < 1):
            raise ValueError('invalid risk score/threshold')
        if score >= threshold:
            # Never delay entry into avoidance, including during safe votes.
            self.backup = True
            self.consecutive_safe = 0
        elif self.backup:
            self.consecutive_safe = (self.consecutive_safe + 1
                                     if score < self.release_ratio * threshold else 0)
            if self.consecutive_safe >= self.safe_steps:
                self.backup = False
                self.consecutive_safe = 0
        return self.backup
