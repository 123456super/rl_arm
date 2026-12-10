"""Existing frozen networks over measured state and the original geometry code."""
from copy import copy, deepcopy
import json
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from .config import ROOT, TRAINING_POLICY_STEPS
from .frames import CoordinateMap
from .scene import MeasuredScene
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent, load_policy_for_evaluation
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.tasks.s0_reaching import build_s0_observation
from rl_risk_sac.tasks.reference_reaching import (
    pose_error, build_reference_observation, PLANE_CLEARANCE_SCALE_M,
    OBSTACLE_CLEARANCE_SCALE_M,
)
from rl_risk_sac.deployment import deterministic_policy_candidates
from rl_risk_sac.risk.common import checkpoint_sha256
from rl_risk_sac.risk.rl_gate import (
    load_gate_for_environment, gate_features, stack_gate_features, compose_gate_actions,
)


class HardwarePolicy:
    def __init__(self, cfg, mode='base'):
        if mode not in ('base', 'gated'):
            raise ValueError('Mode must be base or gated')
        self.cfg, self.mode = cfg, mode
        self.env = None
        torch.set_num_threads(1)
        path = ROOT/(cfg.base_checkpoint if mode == 'base' else cfg.motion_checkpoint)
        payload = torch.load(path, map_location='cpu', weights_only=False)
        training = deepcopy(payload['config'])
        training['device'] = 'cpu'
        if training['thesis']['stage'] != ('s0' if mode == 'base' else 's1'):
            raise ValueError('Wrong policy stage')
        if training['thesis']['control_dt'] != cfg.policy_dt_s or training['thesis']['horizon'] != TRAINING_POLICY_STEPS:
            raise ValueError('Deployment / saved policy time contract mismatch')
        if not np.allclose(np.deg2rad(cfg.home_joint_deg), training['thesis']['fixed_orientation_goal']['initial_joint_positions_rad'], atol=1e-8, rtol=0.):
            raise ValueError('Home joints must equal the saved training initial pose')
        self.training_motion = deepcopy(training['thesis']['joint_motion_controller'])
        self.frames = CoordinateMap()
        self.goal = None
        self.previous_mode = None
        self.pose_hold = 0
        try:
            self.env = ThesisHomotopyEnv(training)
            # Initialise the robot and query model ONLY. Never reset into a
            # generated training scene, never integrate simulated physics.
            self.env._initialize_world()
            self.agent = ThesisPPOAgent(self.env.observation_space.shape[0], 6, training)
            load_policy_for_evaluation(self.agent, payload['agent'])
            self.gate = None
            if mode == 'gated':
                self.gate, _ = load_gate_for_environment(ROOT/cfg.gate_checkpoint, self.env, path)
                base_payload = torch.load(ROOT/cfg.base_checkpoint, map_location='cpu', weights_only=False)
                if any(k not in base_payload['agent']['actor'] or not torch.equal(v, base_payload['agent']['actor'][k])
                       for k, v in payload['agent']['actor'].items()):
                    raise ValueError('Archived Base differs from the frozen Base inside the motion policy')
            for value in vars(self.agent).values():
                if isinstance(value, torch.nn.Module):
                    value.eval().requires_grad_(False)
            controller = self.env.motion_controller
            controller.velocity_limits = np.full(6, cfg.neural.velocity)
            controller.acceleration_limits = np.full(6, cfg.neural.acceleration)
            controller.reset()
            self.env.config['thesis']['joint_motion_controller'].update(
                joint_velocity_limits_rad_s=controller.velocity_limits.tolist(),
                joint_acceleration_limits_rad_s2=controller.acceleration_limits.tolist())
            self.env.horizon = cfg.neural_steps
            self.env.config['thesis']['horizon'] = cfg.neural_steps
            # Match the evaluated 250-step deployment: retain the trained
            # clock for the first 100 steps, then clamp remaining time to zero.
            self.env.config['thesis']['gate_input_horizon_steps'] = TRAINING_POLICY_STEPS
            self.measured_scene = MeasuredScene(self.env, cfg)
            self.manifest = dict(policy=str(path), policy_sha256=checkpoint_sha256(path),
                base_sha256=checkpoint_sha256(ROOT/cfg.base_checkpoint),
                training_motion=self.training_motion,
                deployed_motion=deepcopy(self.env.config['thesis']['joint_motion_controller']),
                input_normalization='saved_training_scales',
                training_horizon_steps=TRAINING_POLICY_STEPS,
                neural_steps=cfg.neural_steps,
                neural_duration_s=cfg.neural_steps*cfg.policy_dt_s,
                gate_input_horizon_steps=TRAINING_POLICY_STEPS,
                gate_remaining_time_after_training_horizon='clamped_to_zero',
                base_prediction='deployed_125Hz_controller_and_measured_geometry',
                gate_contract='original_strict_contract_verified_before_explicit_hardware_speed_adaptation' if self.gate else None,
                dynamic_window_start_s=self.env.dynamic_prediction_window_start_s,
                prediction_times_s=self.env.dynamic_prediction_times.tolist())
            if self.gate:
                self.manifest['gate_sha256'] = checkpoint_sha256(ROOT/cfg.gate_checkpoint)
                self.manifest['hardware_transfer_validated'] = False
        except BaseException:
            self.close()
            raise

    @property
    def controller(self):
        return self.env.motion_controller

    def set_goal(self, feedback, data):
        self.env._set_joint_state(feedback.q, feedback.qd)
        nominal_p, nominal_q = self.env.robot.end_effector_pose()
        p, q = self.frames.robot_pose(feedback.tcp, nominal_q)
        self.start_q, self.start_position, self.start_quaternion = feedback.q.copy(), p.copy(), q.copy()
        gp, gq = self.frames.goal(data, p, q, self.env.fixed_goal_quaternion)
        self.goal = (gp, gq)
        if np.linalg.norm(gp-p) > self.cfg.safety.max_tcp_excursion_m:
            raise ValueError('Target exceeds deployment workspace budget')
        if (Rotation.from_quat(gq)*Rotation.from_quat(self.env.fixed_goal_quaternion).inv()).magnitude() > .05:
            raise ValueError('Frozen policies require the trained fixed target orientation')
        self.env.goal_position, self.env.goal_quaternion = gp.copy(), gq.copy()
        self.env.goal_joint_positions = feedback.q.copy()

    def inspect(self, feedback):
        e, s = self.env, self.cfg.safety
        e._set_joint_state(feedback.q, feedback.qd)
        nominal_p, nominal_q = e.robot.end_effector_pose()
        position, quaternion = self.frames.robot_pose(feedback.tcp, nominal_q)
        if np.linalg.norm(position-nominal_p) > s.fk_position_tolerance_m or (Rotation.from_quat(quaternion)*Rotation.from_quat(nominal_q).inv()).magnitude() > s.fk_orientation_tolerance_rad:
            raise RuntimeError('Actual TCP / nominal FK mismatch exceeds tolerance')
        lower, upper = e.effective_joint_position_limits()
        if np.any(feedback.q < lower) or np.any(feedback.q > upper):
            raise RuntimeError('Joint position limit reached')
        if np.max(np.abs(feedback.q-self.start_q)) > np.deg2rad(s.max_joint_excursion_deg):
            raise RuntimeError('Joint excursion exceeds deployment budget')
        if np.linalg.norm(position-self.start_position) > s.max_tcp_excursion_m or (Rotation.from_quat(quaternion)*Rotation.from_quat(self.start_quaternion).inv()).magnitude() > s.max_tcp_rotation_rad:
            raise RuntimeError('TCP left the reviewed workspace')
        plane, self_gap, external = self.geometry_guard(feedback, update_state=False)
        pe, oe = pose_error(*self.goal, position, quaternion)
        return dict(position=position, quaternion=quaternion,
                    position_error=pe, orientation_error=oe,
                    position_error_m=float(np.linalg.norm(pe)), orientation_error_rad=float(np.linalg.norm(oe)),
                    plane=plane, self_clearance_m=self_gap, external_clearance_m=external)

    def geometry_guard(self, feedback, *, update_state=True):
        e, s = self.env, self.cfg.safety
        if update_state:
            e._set_joint_state(feedback.q, feedback.qd)
        plane = e._plane_geometry()
        self_gap = float(e._self_geometry().distance_min)
        # Use CURRENT measured physical primitives here; the shifted sweep is
        # used by the policy, never as a substitute for present collision checks.
        external = float(np.min(e._mesh_link_clearances(query_distance=.2, include_mounting_plane=False), initial=.2))
        contacts = e._collision_events()
        if (plane is None or plane.distance_min < s.plane_clearance_m
                or self_gap < s.self_clearance_m or external < s.external_clearance_m
                or any(contacts.values())):
            raise RuntimeError(f'Geometry stop: external={external:.4f}, self={self_gap:.4f}, plane={None if plane is None else plane.distance_min}, contacts={contacts}')
        return plane, self_gap, external

    def observation(self, feedback, measured):
        e = self.env
        fields = dict(q=feedback.q, ee_position=measured['position'], ee_quaternion=measured['quaternion'],
            goal_position=self.goal[0], goal_quaternion=self.goal[1],
            position_error=measured['position_error'], orientation_error=measured['orientation_error'],
            normalized_joint_velocity=feedback.qd/e.qdot_observation_scale,
            reference_point_offset_m=e.reference_point_offset_m)
        if self.mode == 'base':
            return build_s0_observation(plane_features=measured['plane'].distances[1:]/PLANE_CLEARANCE_SCALE_M, **fields)
        rows = [np.r_[g.distances/OBSTACLE_CLEARANCE_SCALE_M, g.nearest_direction] for g in e._obstacle_geometries()]
        rows.append(np.r_[measured['plane'].distances/OBSTACLE_CLEARANCE_SCALE_M, measured['plane'].nearest_direction])
        return build_reference_observation(obstacle_features=np.array(rows, dtype=np.float32),
            max_obstacles=e.max_obstacles, obstacle_feature_dim=e.obstacle_feature_dim, **fields)

    def decide(self, feedback, measured, step):
        raw = self.observation(feedback, measured)
        self.env.step_count = step
        if self.mode == 'base':
            base = self.agent.predict_base_actions(raw[None])[0]
            return base.astype(np.float64), dict(base=base.tolist(), residual=[0.]*6, gate_mode=0, gate_preference=None)
        base, full = deterministic_policy_candidates(self.agent, raw[None], self.env)
        # The gate was trained with controller histories divided by TRAINING
        # limits. A read-only shallow view preserves those feature scales;
        # real reachability predictions above still use the deployed limits.
        feature_env = copy(self.env)
        feature_env.motion_controller = copy(self.controller)
        feature_env.motion_controller.velocity_limits = np.array(self.training_motion['joint_velocity_limits_rad_s'])
        feature_env.motion_controller.acceleration_limits = np.array(self.training_motion['joint_acceleration_limits_rad_s2'])
        features = gate_features(feature_env, raw, base[0], full[0], self.previous_mode,
                                 self.pose_hold, self.cfg.final_hold_steps,
                                 swept_transfer=bool(np.any(self.env.obstacle_dynamic_mask)))
        modes, preferences = self.gate.select(stack_gate_features([features]))
        action = compose_gate_actions(base, full, modes)[0].astype(np.float64)
        self.previous_mode = int(modes[0])
        return action, dict(base=base[0].tolist(), residual=(full[0]-base[0]).tolist(),
                            gate_mode=self.previous_mode, gate_preference=float(preferences[0]))

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
