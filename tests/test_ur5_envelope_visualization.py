"""Check rigid following of the calibrated display geometry without a GUI."""

import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/core"))
import visualize_ur5_envelopes as overlay
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.utils.config import load_config


class EnvelopeFollowingTests(unittest.TestCase):
    def setUp(self):
        config = load_config(Path(__file__).resolve().parents[1] / 'configs/mainline/s0.yaml')
        config["device"] = "cpu"
        config["device_selection"]["print_summary"] = False
        self.env = ThesisHomotopyEnv(config)
        self.env._initialize_world()
        self.reference = self.env.fixed_initial_joint_positions.copy()
        self.env._set_joint_state(self.reference)

    def tearDown(self):
        self.env.close()

    def draw(self, *, solid=True, labels=False):
        bindings = []
        with contextlib.redirect_stdout(io.StringIO()):
            bodies = overlay._draw_envelopes(
                self.env, alpha=0.3, labels=labels, solid=solid, line_width=2.0,
                bindings=bindings,
            )
        return bodies, bindings

    def test_part3_preserves_reference_position_and_drawing_preserves_state(self):
        position, quaternion = overlay._world_link_pose(
            self.env, self.env._link_name_to_id["upper_arm_link"]
        )
        rotation = np.array(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)
        expected = np.array(position) + rotation @ [-0.425, 0.0, 0.13585] + [0, 0, -0.010]
        bodies, bindings = self.draw()
        part3 = next(b for b in bindings if np.isclose(
            p.getVisualShapeData(b.body_id, physicsClientId=self.env.client_id)[0][7][0],
            self.env.robot.config.envelopes[2].color[0],
        ))
        actual, _ = p.getBasePositionAndOrientation(
            part3.body_id, physicsClientId=self.env.client_id
        )
        np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=0)
        for body in bodies:
            p.removeBody(body, physicsClientId=self.env.client_id)

        q = self.reference + np.array([0.2, 0.4, -0.3, 0.1, 0.5, -0.2])
        qdot = np.full(6, 0.1)
        self.env._set_joint_state(q, qdot)
        self.draw()
        actual_q, actual_qdot = self.env.robot.joint_state_exact()
        np.testing.assert_array_equal(actual_q, q)
        np.testing.assert_array_equal(actual_qdot, qdot)

    def test_all_eight_parts_follow_links_without_recreation(self):
        rng = np.random.default_rng(137)
        for solid in (True, False):
            with self.subTest(solid=solid):
                self.env._set_joint_state(self.reference)
                bodies, bindings = self.draw(solid=solid)
                self.assertEqual(len(bodies), 8)
                self.assertEqual(len(bindings), 8)
                body_count = p.getNumBodies(physicsClientId=self.env.client_id)
                initial_world = np.array([
                    p.getBasePositionAndOrientation(b, physicsClientId=self.env.client_id)[0]
                    for b in bodies
                ])
                max_world_motion = 0.0
                for _ in range(40):
                    self.env._set_joint_state(self.reference + rng.uniform(-np.pi, np.pi, 6))
                    overlay.update_link_visuals(self.env, bindings)
                    for index, binding in enumerate(bindings):
                        position, quaternion = p.getBasePositionAndOrientation(
                            binding.body_id, physicsClientId=self.env.client_id
                        )
                        link_position, link_quaternion = overlay._world_link_pose(
                            self.env, binding.link_id
                        )
                        rotation = np.array(p.getMatrixFromQuaternion(link_quaternion)).reshape(3, 3)
                        local_position = rotation.T @ (np.array(position) - link_position)
                        np.testing.assert_allclose(
                            local_position, binding.local_position, atol=1e-9, rtol=0
                        )
                        actual_axis = np.array(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)[:, 2]
                        expected_axis = rotation @ np.array(
                            p.getMatrixFromQuaternion(binding.local_quaternion)
                        ).reshape(3, 3)[:, 2]
                        np.testing.assert_allclose(actual_axis, expected_axis, atol=5e-7)
                        max_world_motion = max(
                            max_world_motion, np.linalg.norm(np.array(position) - initial_world[index])
                        )
                    self.assertEqual(p.getNumBodies(physicsClientId=self.env.client_id), body_count)
                self.assertGreater(max_world_motion, 0.1)
                for body in bodies:
                    p.removeBody(body, physicsClientId=self.env.client_id)

    def test_labels_and_wireframes_are_attached_to_display_bodies(self):
        with patch.object(overlay.p, "addUserDebugLine", return_value=-1) as lines, \
             patch.object(overlay.p, "addUserDebugText", return_value=-1) as texts:
            bodies, _ = self.draw(solid=False, labels=True)
        self.assertEqual(texts.call_count, 10)
        self.assertGreater(lines.call_count, 100)
        for call in [*texts.call_args_list, *lines.call_args_list]:
            self.assertIn(call.kwargs["parentObjectUniqueId"], bodies)
            self.assertEqual(call.kwargs["parentLinkIndex"], -1)

    def test_collision_mesh_display_follows_its_links(self):
        bindings = []
        bodies = overlay._draw_collision_meshes(self.env, alpha=1.0, bindings=bindings)
        self.assertEqual(len(bodies), len(bindings))
        self.assertGreater(len(bindings), 0)
        self.env._set_joint_state(self.reference + 0.5)
        overlay.update_link_visuals(self.env, bindings)
        for binding in bindings:
            position, _ = p.getBasePositionAndOrientation(binding.body_id, physicsClientId=self.env.client_id)
            link_position, quaternion = overlay._world_link_pose(self.env, binding.link_id)
            rotation = np.array(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)
            np.testing.assert_allclose(
                rotation.T @ (np.array(position) - link_position),
                binding.local_position, atol=1e-9, rtol=0,
            )

    def test_motion_demo_returns_to_reference_and_respects_limits(self):
        lower, upper = self.env.effective_joint_position_limits()
        for joint in range(6):
            q, active = overlay.motion_demo_pose(
                self.reference, 12.0 * joint, amplitude_rad=0.3,
                period_seconds=12.0, lower=lower, upper=upper,
            )
            self.assertEqual(active, joint)
            np.testing.assert_array_equal(q, self.reference)
        q, _ = overlay.motion_demo_pose(
            upper - 0.01, 3.0, amplitude_rad=0.3, period_seconds=12.0,
            lower=lower, upper=upper,
        )
        self.assertTrue(np.all(q <= upper))
        self.assertTrue(np.all(q >= lower))


if __name__ == "__main__":
    unittest.main()
