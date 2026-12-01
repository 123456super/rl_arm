"""S0 observation contract, independent of the S1/S2 obstacle-set capacity."""
import numpy as np

from rl_risk_sac.robots.ur5_envelopes import ENVELOPE_COUNT
from rl_risk_sac.tasks.reference_reaching import build_reference_state

S0_PLANE_FEATURE_DIM = ENVELOPE_COUNT - 1
S0_STATE_DIM = 22
S0_OBSERVATION_DIM = S0_STATE_DIM + S0_PLANE_FEATURE_DIM
S0_POLICY_CONTRACT = "ppo_s0_reaching22_actorcritic_plane7_scaled_v6"


def s0_observation_affine(scaling):
    """Fixed input transform; plane clearances are already scaled upstream.

    Raw layout: q[0:6], TCP position[6:9], quaternion[9:13], goal[13:16],
    position error[16:19], rotation vector[19:22], plane clearances[22:29].
    No clipping or running statistics are applied.
    """
    lower = np.asarray(scaling["joint_lower_limits_rad"], dtype=np.float64)
    upper = np.asarray(scaling["joint_upper_limits_rad"], dtype=np.float64)
    position_scale = float(scaling["position_error_scale_m"])
    if (lower.shape != (6,) or upper.shape != (6,)
            or not np.isfinite(lower).all() or not np.isfinite(upper).all()
            or np.any(upper <= lower)):
        raise ValueError("S0 input scaling requires six finite joint limit pairs")
    if not np.isfinite(position_scale) or position_scale <= 0.0:
        raise ValueError("S0 position_error_scale_m must be positive and finite")
    scale = np.ones(S0_OBSERVATION_DIM, dtype=np.float32)
    offset = np.zeros(S0_OBSERVATION_DIM, dtype=np.float32)
    scale[:6] = 2.0 / (upper - lower)
    offset[:6] = -(upper + lower) / (upper - lower)
    scale[16:19] = 1.0 / position_scale
    return scale, offset


def s0_state_from_reference(state):
    """Keep robot/goal pose and vector errors; omit constants, scalar errors and velocity."""
    return state[..., list(range(16)) + list(range(22, 28))]


def build_s0_observation(*, plane_features=None, **state):
    # S0 does not observe joint velocity; S1/S2 retain their separate contract.
    state.pop("normalized_joint_velocity", None)
    base = s0_state_from_reference(build_reference_state(**state))
    plane = (np.zeros(S0_PLANE_FEATURE_DIM, dtype=np.float32)
             if plane_features is None else np.asarray(plane_features, dtype=np.float32))
    if plane.shape != (S0_PLANE_FEATURE_DIM,):
        raise ValueError("S0 plane features must have seven clearances for envelopes 2 through 8")
    observation = np.concatenate([base, plane]).astype(np.float32)
    if observation.shape != (S0_OBSERVATION_DIM,) or not np.isfinite(observation).all():
        raise ValueError("invalid S0 observation")
    return observation
