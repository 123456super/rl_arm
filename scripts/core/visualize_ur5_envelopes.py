#!/usr/bin/env python3
"""Inspect the shared eight-envelope UR5 geometry and rigid-link following."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import (
    ThesisHomotopyEnv,
)
from rl_risk_sac.utils.config import load_config
from rl_risk_sac.robots.ur5_envelopes import (
    COLLISION_LINK_NAMES, segment_quaternion as _segment_quaternion,
)
from visualize_thesis_ppo import (
    CameraInputState, keep_camera_interactive, update_camera_from_input,
)


ROOT = Path(__file__).resolve().parents[2]


@dataclass
class LinkVisualBinding:
    """A display body's fixed transform relative to one physical robot link."""

    body_id: int
    link_id: int
    local_position: np.ndarray
    local_quaternion: tuple[float, ...]


@dataclass
class DebugFrame:
    """Convert initial world debug geometry into an attached display body frame."""

    body_id: int
    origin: np.ndarray
    rotation: np.ndarray

    def local(self, point: np.ndarray) -> list[float]:
        return (self.rotation.T @ (np.asarray(point) - self.origin)).tolist()


def _debug_line(
    client_id: int, start: np.ndarray, end: np.ndarray,
    color: tuple[float, float, float], line_width: float,
    frame: DebugFrame | None = None,
) -> None:
    attachment = {} if frame is None else {
        "parentObjectUniqueId": frame.body_id, "parentLinkIndex": -1,
    }
    p.addUserDebugLine(
        np.asarray(start).tolist() if frame is None else frame.local(start),
        np.asarray(end).tolist() if frame is None else frame.local(end),
        list(color), lineWidth=line_width, physicsClientId=client_id,
        **attachment,
    )


def _create_link_visual(
    env: ThesisHomotopyEnv, *, visual: int, position: np.ndarray,
    quaternion: list[float] | tuple[float, ...], link_id: int,
    bindings: list[LinkVisualBinding] | None,
) -> tuple[int, DebugFrame]:
    """Create one display body; cache its local transform for in-place updates."""
    position = np.asarray(position, dtype=np.float64)
    body = p.createMultiBody(
        baseMass=0.0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=visual,
        basePosition=position.tolist(), baseOrientation=quaternion,
        physicsClientId=env.client_id,
    )
    link_position, link_quaternion = _world_link_pose(env, link_id)
    link_rotation = np.asarray(
        p.getMatrixFromQuaternion(link_quaternion), dtype=np.float64
    ).reshape(3, 3)
    inverse_quaternion = p.invertTransform([0, 0, 0], link_quaternion)[1]
    local_quaternion = p.multiplyTransforms(
        [0, 0, 0], inverse_quaternion, [0, 0, 0], quaternion
    )[1]
    if bindings is not None:
        bindings.append(LinkVisualBinding(
            body, link_id, link_rotation.T @ (position - link_position),
            tuple(local_quaternion),
        ))
    return body, DebugFrame(
        body, position,
        np.asarray(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3),
    )


def update_link_visuals(
    env: ThesisHomotopyEnv, bindings: list[LinkVisualBinding],
) -> None:
    """Follow the robot by updating existing bodies, without recreating geometry."""
    poses = {}
    for binding in bindings:
        if binding.link_id not in poses:
            position, quaternion = _world_link_pose(env, binding.link_id)
            rotation = np.asarray(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)
            poses[binding.link_id] = (np.asarray(position), quaternion, rotation)
        position, quaternion, rotation = poses[binding.link_id]
        world_position = position + rotation @ binding.local_position
        world_quaternion = p.multiplyTransforms(
            [0, 0, 0], quaternion, [0, 0, 0], binding.local_quaternion
        )[1]
        p.resetBasePositionAndOrientation(
            binding.body_id, world_position.tolist(), world_quaternion,
            physicsClientId=env.client_id,
        )


def _draw_envelope_label(
    client_id: int,
    text: str,
    anchor: np.ndarray,
    position: np.ndarray,
    color: tuple[float, float, float],
    frame: DebugFrame | None = None,
) -> None:
    """Connect a unique part ID to its envelope for geometry discussions."""
    _debug_line(client_id, anchor, position, color, 1.0, frame)
    attachment = {} if frame is None else {
        "parentObjectUniqueId": frame.body_id, "parentLinkIndex": -1,
    }
    p.addUserDebugText(
        text, position.tolist() if frame is None else frame.local(position),
        textColorRGB=list(color), textSize=0.9,
        physicsClientId=client_id, **attachment,
    )


def _world_link_pose(env: ThesisHomotopyEnv, link_id: int):
    if link_id < 0:
        return p.getBasePositionAndOrientation(
            env.robot_id, physicsClientId=env.client_id
        )
    state = p.getLinkState(
        env.robot_id,
        link_id,
        computeForwardKinematics=True,
        physicsClientId=env.client_id,
    )
    return state[4], state[5]


def _draw_collision_meshes(
    env: ThesisHomotopyEnv, *, alpha: float,
    bindings: list[LinkVisualBinding] | None = None,
) -> list[int]:
    """Draw the exact URDF collision STL of each safety link in grey."""
    bodies: list[int] = []
    rgba = [0.58, 0.61, 0.65, float(alpha)]
    for link_name in COLLISION_LINK_NAMES:
        link_id = env._link_name_to_id[link_name]
        link_position, link_quaternion = _world_link_pose(env, link_id)
        for shape in p.getCollisionShapeData(
            env.robot_id, link_id, physicsClientId=env.client_id
        ):
            geometry_type = int(shape[2])
            if geometry_type != p.GEOM_MESH:
                raise RuntimeError(
                    f"expected mesh collision geometry for {link_name}, "
                    f"got type {geometry_type}"
                )
            mesh_path = shape[4]
            if isinstance(mesh_path, bytes):
                mesh_path = mesh_path.decode("utf-8")
            world_position, world_quaternion = p.multiplyTransforms(
                link_position,
                link_quaternion,
                shape[5],
                shape[6],
            )
            visual = p.createVisualShape(
                p.GEOM_MESH,
                fileName=str(mesh_path),
                meshScale=list(shape[3]),
                rgbaColor=rgba,
                physicsClientId=env.client_id,
            )
            body, _ = _create_link_visual(
                env, visual=visual, position=np.asarray(world_position),
                quaternion=world_quaternion, link_id=link_id, bindings=bindings,
            )
            bodies.append(body)
        # Completely hide the decorative DAE mesh. Leaving even a small alpha
        # makes the DAE, collision STL and capsule overlay look like multiple
        # misaligned robots instead of one mesh with one safety envelope.
        p.changeVisualShape(
            env.robot_id,
            link_id,
            rgbaColor=[0.45, 0.45, 0.45, 0.0],
            physicsClientId=env.client_id,
        )
    return bodies


def _draw_polyline(
    client_id: int,
    points: np.ndarray,
    color: tuple[float, float, float],
    line_width: float,
    frame: DebugFrame | None = None,
) -> None:
    for start, end in zip(points[:-1], points[1:], strict=True):
        _debug_line(client_id, start, end, color, line_width, frame)


def _circle_points(
    center: np.ndarray,
    first_axis: np.ndarray,
    second_axis: np.ndarray,
    radius: float,
    samples: int = 32,
) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, samples + 1)
    return center + radius * (
        np.cos(angles)[:, None] * first_axis
        + np.sin(angles)[:, None] * second_axis
    )


def _draw_capsule_wireframe(
    client_id: int,
    start: np.ndarray,
    end: np.ndarray,
    radius: float,
    color: tuple[float, float, float],
    line_width: float,
    frame: DebugFrame | None = None,
) -> None:
    """Draw a capsule outline without creating a second solid robot shape."""
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length <= 1.0e-9:
        axes = np.eye(3, dtype=np.float64)
        for first, second in ((0, 1), (0, 2), (1, 2)):
            _draw_polyline(
                client_id,
                _circle_points(start, axes[first], axes[second], radius),
                color,
                line_width,
                frame,
            )
        return

    axis = direction / length
    reference = (
        np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(axis[2])) > 0.90
        else np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    )
    first_axis = np.cross(axis, reference)
    first_axis /= np.linalg.norm(first_axis)
    second_axis = np.cross(axis, first_axis)
    for center in (start, 0.5 * (start + end), end):
        _draw_polyline(
            client_id,
            _circle_points(center, first_axis, second_axis, radius),
            color,
            line_width,
            frame,
        )

    cap_angles_start = np.linspace(-0.5 * np.pi, 0.0, 9)
    cap_angles_end = np.linspace(0.0, 0.5 * np.pi, 9)
    for azimuth in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
        radial = np.cos(azimuth) * first_axis + np.sin(azimuth) * second_axis
        start_cap = start + radius * (
            np.cos(cap_angles_start)[:, None] * radial
            + np.sin(cap_angles_start)[:, None] * axis
        )
        end_cap = end + radius * (
            np.cos(cap_angles_end)[:, None] * radial
            + np.sin(cap_angles_end)[:, None] * axis
        )
        meridian = np.concatenate((start_cap, end_cap), axis=0)
        _draw_polyline(client_id, meridian, color, line_width, frame)


def _draw_cylinder_wireframe(
    client_id: int, start: np.ndarray, end: np.ndarray, radius: float,
    color: tuple[float, float, float], line_width: float,
    frame: DebugFrame | None = None,
) -> None:
    """Draw flat circular ends and straight cylinder sides."""
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length <= 1.0e-9:
        raise ValueError("cylinder must have positive length")
    axis /= length
    reference = np.asarray(
        [1.0, 0.0, 0.0] if abs(float(axis[2])) > 0.9 else [0.0, 0.0, 1.0]
    )
    first = np.cross(axis, reference)
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    for center in (start, 0.5 * (start + end), end):
        _draw_polyline(
            client_id, _circle_points(center, first, second, radius),
            color, line_width, frame,
        )
    for angle in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
        radial = radius * (np.cos(angle) * first + np.sin(angle) * second)
        _draw_polyline(
            client_id, np.asarray([start + radial, end + radial]), color, line_width,
            frame,
        )


def _draw_envelopes(
    env: ThesisHomotopyEnv, *, alpha: float, labels: bool, solid: bool,
    line_width: float, bindings: list[LinkVisualBinding] | None = None,
) -> list[int]:
    """Display the exact same eight state objects used by training geometry."""
    bodies = []
    for envelope in env.robot.envelopes():
        start, end = envelope.start, envelope.end
        midpoint = envelope.center
        rgb = envelope.color
        if solid:
            args = {"rgbaColor": [*rgb, float(alpha)], "physicsClientId": env.client_id}
            if envelope.shape == "sphere":
                visual = p.createVisualShape(p.GEOM_SPHERE, radius=envelope.radius, **args)
            else:
                visual = p.createVisualShape(
                    p.GEOM_CYLINDER if envelope.shape == "cylinder" else p.GEOM_CAPSULE,
                    radius=envelope.radius, length=envelope.length, **args,
                )
        else:
            visual = -1
        body, frame = _create_link_visual(
            env, visual=visual, position=midpoint,
            quaternion=_segment_quaternion(start, end),
            link_id=env._link_name_to_id[envelope.link_name], bindings=bindings,
        )
        bodies.append(body)
        if not solid:
            draw = (
                _draw_cylinder_wireframe
                if envelope.shape == "cylinder" else _draw_capsule_wireframe
            )
            draw(env.client_id, start, end, envelope.radius, rgb, line_width, frame)
        if labels:
            if envelope.name in {"6", "7"}:
                axis = (end - start) / envelope.length
                _debug_line(env.client_id, start, end, rgb, 2.0, frame)
                for suffix, endpoint, sign in (("-", start, -1), ("+", end, 1)):
                    _draw_envelope_label(
                        env.client_id, envelope.name + suffix, endpoint,
                        endpoint + sign * 0.065 * axis, rgb, frame,
                    )
            else:
                _draw_envelope_label(
                    env.client_id, envelope.name, midpoint,
                    midpoint + [0.0, 0.0, envelope.radius + 0.025], rgb, frame,
                )
        print(
            f"{envelope.name}: shape={envelope.shape}, anchor={envelope.link_name}, "
            f"radius={1000 * envelope.radius:.2f}mm, length={1000 * envelope.length:.2f}mm"
        )
    return bodies


def motion_demo_pose(
    reference: np.ndarray, elapsed: float, *, amplitude_rad: float,
    period_seconds: float, lower: np.ndarray, upper: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Move one joint at a time; return smoothly to the reference between joints."""
    joint = int(elapsed // period_seconds) % 6
    phase = (elapsed % period_seconds) / period_seconds
    q = np.asarray(reference, dtype=np.float64).copy()
    # The cubed sine has zero velocity at each transition between joints.
    q[joint] += amplitude_rad * np.sin(2.0 * np.pi * phase) ** 3
    return np.clip(q, lower, upper), joint


def _run_motion_demo(
    env: ThesisHomotopyEnv, bindings: list[LinkVisualBinding],
    reference: np.ndarray, args: argparse.Namespace,
) -> None:
    """Exercise forward kinematics and overlay following; no policy or physics step."""
    lower, upper = env.effective_joint_position_limits()
    duration = args.hold_seconds
    if args.headless and duration is None:
        duration = 6.0 * args.motion_period_seconds
    camera = CameraInputState()
    start = time.monotonic()
    frame_number = 0
    last_joint = None
    while p.isConnected(env.client_id) and not camera.close_requested:
        elapsed = (
            frame_number / args.motion_fps
            if args.headless else time.monotonic() - start
        )
        if duration is not None and elapsed > duration:
            break
        q, joint = motion_demo_pose(
            reference, elapsed, amplitude_rad=np.deg2rad(args.motion_amplitude_deg),
            period_seconds=args.motion_period_seconds, lower=lower, upper=upper,
        )
        env._set_joint_state(q)
        update_link_visuals(env, bindings)
        if joint != last_joint:
            print(
                f"motion_demo: joint={joint + 1} "
                f"({env.config['robot']['joint_names'][joint]}), "
                f"elapsed={elapsed:.1f}s, attached_visuals={len(bindings)}",
                flush=True,
            )
            last_joint = joint
        if not args.headless:
            update_camera_from_input(
                env.client_id, camera, initial_distance=args.camera_distance,
                initial_yaw=args.camera_yaw, initial_pitch=args.camera_pitch,
                initial_target=tuple(args.camera_target),
            )
        frame_number += 1
        if not args.headless:
            time.sleep(max(0.0, start + frame_number / args.motion_fps - time.monotonic()))
    print(f"motion_demo: completed frames={frame_number}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments/paper_full.yaml"),
    )
    parser.add_argument(
        "--joint-degrees",
        type=float,
        nargs=6,
        metavar=("Q1", "Q2", "Q3", "Q4", "Q5", "Q6"),
        help="Pose to inspect; defaults to the configured fixed initial pose.",
    )
    parser.add_argument(
        "--view",
        choices=("robot", "robot-envelope", "collision", "overlay"),
        default="robot",
        help=(
            "robot shows only the intact URDF visual model; robot-envelope "
            "adds solid transparent envelopes directly to that model; collision "
            "shows only collision STL meshes; overlay adds envelope wireframes"
        ),
    )
    parser.add_argument("--envelope-alpha", type=float, default=0.30)
    parser.add_argument("--mesh-alpha", type=float, default=1.0)
    parser.add_argument(
        "--solid-envelopes",
        action="store_true",
        help="Use the former solid translucent overlay instead of wireframes.",
    )
    parser.add_argument("--envelope-line-width", type=float, default=2.0)
    parser.add_argument("--no-labels", action="store_true")
    parser.add_argument("--camera-distance", type=float, default=1.35)
    parser.add_argument("--camera-yaw", type=float, default=45.0)
    parser.add_argument("--camera-pitch", type=float, default=-25.0)
    parser.add_argument(
        "--camera-target",
        type=float,
        nargs=3,
        default=(0.0, 0.25, 0.30),
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument("--hold-seconds", type=float)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--animate", action="store_true",
        help="Cycle through all six joints to inspect link-attached geometry.",
    )
    parser.add_argument("--motion-amplitude-deg", type=float, default=20.0)
    parser.add_argument(
        "--motion-period-seconds", type=float, default=12.0,
        help="Time for each joint's complete excursion and return.",
    )
    parser.add_argument("--motion-fps", type=float, default=60.0)
    args = parser.parse_args()
    for name in ("envelope_alpha", "mesh_alpha"):
        value = float(getattr(args, name))
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")
    if args.hold_seconds is not None and (
        not np.isfinite(args.hold_seconds) or args.hold_seconds < 0.0
    ):
        parser.error("--hold-seconds must be finite and non-negative")
    if (
        not np.isfinite(args.envelope_line_width)
        or args.envelope_line_width <= 0.0
    ):
        parser.error("--envelope-line-width must be finite and positive")
    for name in ("motion_amplitude_deg", "motion_period_seconds", "motion_fps"):
        value = float(getattr(args, name))
        if not np.isfinite(value) or value <= 0.0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    return args


def main() -> None:
    args = parse_args()
    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    config = load_config(config_path)
    config["device"] = "cpu"
    config["device_selection"]["print_summary"] = False
    env = ThesisHomotopyEnv(
        config,
        render_mode=None if args.headless else "human",
    )
    try:
        env._initialize_world()
        joint_positions = (
            env.fixed_initial_joint_positions.copy()
            if args.joint_degrees is None
            else np.deg2rad(np.asarray(args.joint_degrees, dtype=np.float64))
        )
        env._set_joint_state(joint_positions)
        p.performCollisionDetection(physicsClientId=env.client_id)
        bindings: list[LinkVisualBinding] = []
        if args.view in ("collision", "overlay"):
            _draw_collision_meshes(env, alpha=args.mesh_alpha, bindings=bindings)
        if args.view in ("robot-envelope", "overlay"):
            _draw_envelopes(
                env,
                alpha=args.envelope_alpha,
                labels=not args.no_labels,
                solid=bool(args.view == "robot-envelope" or args.solid_envelopes),
                line_width=args.envelope_line_width,
                bindings=bindings,
            )
        print(f"joint_degrees={np.rad2deg(joint_positions).tolist()}")
        print(f"view={args.view}")
        if args.view == "robot":
            print("legend: original URDF visual model only")
        elif args.view == "robot-envelope":
            print(
                "legend: original URDF visual model + colored transparent "
                "safety envelope"
            )
        elif args.view == "collision":
            print("legend: grey=URDF collision mesh only")
        else:
            print(
                "legend: grey=URDF collision mesh; colored wireframe=grouped "
                "safety envelopes"
            )
        if args.headless:
            if args.animate:
                _run_motion_demo(env, bindings, joint_positions, args)
            return
        p.configureDebugVisualizer(
            p.COV_ENABLE_GUI, 1, physicsClientId=env.client_id
        )
        p.resetDebugVisualizerCamera(
            cameraDistance=args.camera_distance,
            cameraYaw=args.camera_yaw,
            cameraPitch=args.camera_pitch,
            cameraTargetPosition=args.camera_target,
            physicsClientId=env.client_id,
        )
        view_text = {
            "robot": "Original URDF visual model only",
            "robot-envelope": "URDF robot | Color: transparent safety envelope",
            "collision": "URDF collision mesh only",
            "overlay": "Grey collision mesh | Color envelope wireframe",
        }[args.view]
        p.addUserDebugText(
            view_text + " | middle-drag rotate | right-drag pan | X/Enter close",
            [0.0, 0.0, 0.90],
            textColorRGB=[0.05, 0.05, 0.05],
            textSize=1.1,
            physicsClientId=env.client_id,
        )
        if args.animate:
            _run_motion_demo(env, bindings, joint_positions, args)
        else:
            keep_camera_interactive(
                env.client_id,
                CameraInputState(),
                initial_distance=args.camera_distance,
                initial_yaw=args.camera_yaw,
                initial_pitch=args.camera_pitch,
                initial_target=tuple(args.camera_target),
                hold_seconds=args.hold_seconds,
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
