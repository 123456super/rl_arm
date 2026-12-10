"""Explicit units, reviewed motion profiles, and bounded deployment budgets."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
import math
import yaml

ROOT = Path(__file__).resolve().parents[3]
TRAINING_POLICY_STEPS = 100


@dataclass(frozen=True)
class Profile:
    velocity_deg_s: float
    acceleration_deg_s2: float

    def __post_init__(self):
        if not (0 < self.velocity_deg_s <= 5 and 0 < self.acceleration_deg_s2 <= 20):
            raise ValueError('First hardware deployment is bounded by 5 deg/s and 20 deg/s^2')

    @property
    def velocity(self):
        return math.radians(self.velocity_deg_s)

    @property
    def acceleration(self):
        return math.radians(self.acceleration_deg_s2)


@dataclass(frozen=True)
class Safety:
    feedback_timeout_s: float = .1
    max_servo_lateness_s: float = .1
    scene_max_age_s: float = .15
    measured_speed_abort_deg_s: float = 6.
    external_clearance_m: float = .02
    self_clearance_m: float = .005
    plane_clearance_m: float = .03
    obstacle_inflation_m: float = .01
    initial_joint_tolerance_deg: float = .1
    fk_position_tolerance_m: float = .008
    fk_orientation_tolerance_rad: float = .05
    max_joint_excursion_deg: float = 90.
    max_tcp_excursion_m: float = .6
    max_tcp_rotation_rad: float = .6
    watchdog_hz: float = 10.
    dynamic_speed_limit_m_s: float = .01

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError('Safety settings must be positive and finite')
        if self.feedback_timeout_s > .2 or self.scene_max_age_s > .5 or self.max_servo_lateness_s > .2:
            raise ValueError('Feedback / scene / servo timeout is too large')


@dataclass(frozen=True)
class LQRSettings:
    enabled: bool = True
    steps: int = 20
    position_m: float = .001
    orientation_rad: float = .003490658503988659
    hold_steps: int = 5
    max_increment_deg: float = 1.
    max_local_joint_displacement_rad: float = .15
    max_position_error_m: float = .020
    nominal_velocity_lag_s: float = .04
    jacobian_damping: float = .001

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError('lqr.enabled must be boolean')
        for name, value in asdict(self).items():
            if name != 'enabled' and (not math.isfinite(value) or value <= 0):
                raise ValueError(f'Invalid LQR setting {name}')
        if not isinstance(self.steps, int) or not isinstance(self.hold_steps, int) or self.steps < self.hold_steps:
            raise ValueError('Invalid LQR step / hold budget')


@dataclass(frozen=True)
class HardwareConfig:
    ip: str = '192.168.50.2'
    servo_hz: int = 125
    policy_dt_s: float = .4
    neural_steps: int = 250
    final_hold_steps: int = 5
    arrival_position_m: float = .005
    arrival_orientation_rad: float = .05
    home_joint_deg: tuple = (60., -90., 90., -90., -90., -120.)
    base_checkpoint: str = 'outputs/base_models/s0_base_direct29_scaled_cb31_10deg_kp3_h100/s0_base.pt'
    motion_checkpoint: str = 'outputs/base_models/s2_target_linear_structure_mix_rl_gate/motion_policy.pt'
    gate_checkpoint: str = 'outputs/base_models/s2_target_linear_structure_mix_rl_gate/rl_gate.pt'
    home: Profile = field(default_factory=lambda: Profile(5., 5.))
    neural: Profile = field(default_factory=lambda: Profile(5., 20.))
    precision: Profile = field(default_factory=lambda: Profile(1., 5.))
    safety: Safety = field(default_factory=Safety)
    lqr: LQRSettings = field(default_factory=LQRSettings)

    def __post_init__(self):
        if self.servo_hz != 125 or self.policy_dt_s != .4:
            raise ValueError('Saved policies and this CB3 adapter require 125 Hz / 0.4 s')
        if (type(self.neural_steps) is not int or self.neural_steps not in {100, 250}
                or self.final_hold_steps != 5):
            raise ValueError('Reviewed hardware budgets are 100 or 250 decisions with final 5-pose hold')
        if (len(self.home_joint_deg) != 6 or any(not math.isfinite(x) or abs(x) >= 360 for x in self.home_joint_deg)
                or not 0 < self.arrival_position_m <= .005 or not 0 < self.arrival_orientation_rad <= .05):
            raise ValueError('Invalid home pose or arrival threshold')
        if self.lqr.position_m >= self.arrival_position_m or self.lqr.orientation_rad >= self.arrival_orientation_rad:
            raise ValueError('LQR precision must be tighter than neural arrival')
        if self.precision.velocity > self.neural.velocity or self.precision.acceleration > self.neural.acceleration:
            raise ValueError('Precision profile must fit within global motion limits')

    @property
    def dt(self):
        return 1./self.servo_hz


def load_hardware_config(path=None):
    path = ROOT/'configs/hardware/ur5.yaml' if path is None else Path(path)
    raw = yaml.safe_load(path.read_text()) or {}
    for key in ('home', 'neural', 'precision'):
        if key in raw:
            raw[key] = Profile(**raw[key])
    for key, cls in (('safety', Safety), ('lqr', LQRSettings)):
        if key in raw:
            raw[key] = cls(**raw[key])
    return HardwareConfig(**raw)
