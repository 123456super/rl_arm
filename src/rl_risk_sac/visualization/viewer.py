"""Shared target drawing and interactive viewer controls."""

from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p


@dataclass
class CameraInputState:
    """Persistent mouse state for smooth rotate and pan controls."""

    drag_mode: str | None = None
    drag_button_index: int | None = None
    last_mouse_x: float | None = None
    last_mouse_y: float | None = None
    last_poll_time: float | None = None
    close_requested: bool = False


def draw_goal(client_id: int, position: np.ndarray, quaternion: np.ndarray) -> None:
    """Draw a target sphere and RGB orientation axes without collision geometry."""
    visual = p.createVisualShape(
        p.GEOM_SPHERE,
        radius=0.015,
        rgbaColor=[0.1, 1.0, 0.1, 0.65],
        physicsClientId=client_id,
    )
    p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=-1,
        baseVisualShapeIndex=visual,
        basePosition=position.tolist(),
        physicsClientId=client_id,
    )
    rotation = np.asarray(
        p.getMatrixFromQuaternion(quaternion.tolist()), dtype=np.float64
    ).reshape(3, 3)
    colors = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.4, 1.0])
    for axis, color in enumerate(colors):
        endpoint = position + 0.08 * rotation[:, axis]
        p.addUserDebugLine(
            position.tolist(),
            endpoint.tolist(),
            color,
            lineWidth=3.0,
            physicsClientId=client_id,
        )


def update_camera_from_input(
    client_id: int,
    state: CameraInputState,
    *,
    initial_distance: float,
    initial_yaw: float,
    initial_pitch: float,
    initial_target: tuple[float, float, float],
) -> None:
    """Apply smooth keyboard, middle-button rotate, and right-button pan."""
    now = time.monotonic()
    elapsed = 0.0 if state.last_poll_time is None else now - state.last_poll_time
    state.last_poll_time = now
    elapsed = float(np.clip(elapsed, 0.0, 0.05))
    events = p.getKeyboardEvents(physicsClientId=client_id)
    active_mask = p.KEY_IS_DOWN | p.KEY_WAS_TRIGGERED

    def active(key: int) -> bool:
        return bool(events.get(key, 0) & active_mask)

    if active(ord("x")) or active(p.B3G_RETURN):
        state.close_requested = True
    controlled_keys = (
        p.B3G_LEFT_ARROW,
        p.B3G_RIGHT_ARROW,
        p.B3G_UP_ARROW,
        p.B3G_DOWN_ARROW,
        ord("w"),
        ord("s"),
        ord("a"),
        ord("d"),
        ord("q"),
        ord("e"),
        ord("r"),
    )
    rotate_delta_x = 0.0
    rotate_delta_y = 0.0
    pan_delta_x = 0.0
    pan_delta_y = 0.0
    for event in p.getMouseEvents(physicsClientId=client_id):
        event_type, mouse_x, mouse_y, button_index, button_state = event
        if event_type == 2 and button_index in (1, 2):
            if button_state & p.KEY_WAS_TRIGGERED and state.drag_button_index is None:
                state.drag_button_index = int(button_index)
                state.drag_mode = "rotate" if button_index == 1 else "pan"
                state.last_mouse_x = float(mouse_x)
                state.last_mouse_y = float(mouse_y)
            if (
                button_state & p.KEY_WAS_RELEASED
                and button_index == state.drag_button_index
            ):
                state.drag_mode = None
                state.drag_button_index = None
                state.last_mouse_x = None
                state.last_mouse_y = None
        elif event_type == 1 and state.drag_mode is not None:
            if state.last_mouse_x is not None and state.last_mouse_y is not None:
                delta_x = float(mouse_x) - state.last_mouse_x
                delta_y = float(mouse_y) - state.last_mouse_y
                if state.drag_mode == "rotate":
                    rotate_delta_x += delta_x
                    rotate_delta_y += delta_y
                else:
                    pan_delta_x += delta_x
                    pan_delta_y += delta_y
            state.last_mouse_x = float(mouse_x)
            state.last_mouse_y = float(mouse_y)
    keyboard_active = any((active(key) for key in controlled_keys))
    mouse_active = any(
        (
            delta != 0.0
            for delta in (rotate_delta_x, rotate_delta_y, pan_delta_x, pan_delta_y)
        )
    )
    if not keyboard_active and (not mouse_active):
        return
    if active(ord("r")):
        distance = initial_distance
        yaw = initial_yaw
        pitch = initial_pitch
        target = np.asarray(initial_target, dtype=np.float64)
    else:
        camera = p.getDebugVisualizerCamera(physicsClientId=client_id)
        yaw = float(camera[8])
        pitch = float(camera[9])
        distance = float(camera[10])
        target = np.asarray(camera[11], dtype=np.float64)
        yaw += (
            90.0
            * elapsed
            * (float(active(p.B3G_RIGHT_ARROW)) - float(active(p.B3G_LEFT_ARROW)))
        )
        pitch += (
            90.0
            * elapsed
            * (float(active(p.B3G_UP_ARROW)) - float(active(p.B3G_DOWN_ARROW)))
        )
        yaw += 0.25 * rotate_delta_x
        pitch -= 0.25 * rotate_delta_y
        target[2] += 0.3 * elapsed * (float(active(ord("w"))) - float(active(ord("s"))))
        target[0] += 0.3 * elapsed * (float(active(ord("d"))) - float(active(ord("a"))))
        distance += 1.0 * elapsed * (float(active(ord("q"))) - float(active(ord("e"))))
        if pan_delta_x != 0.0 or pan_delta_y != 0.0:
            horizontal = np.asarray(camera[6], dtype=np.float64)
            vertical = np.asarray(camera[7], dtype=np.float64)
            horizontal /= max(float(np.linalg.norm(horizontal)), 1e-12)
            vertical /= max(float(np.linalg.norm(vertical)), 1e-12)
            pan_scale = max(distance, 0.25) * 0.0015
            target -= pan_scale * pan_delta_x * horizontal
            target += pan_scale * pan_delta_y * vertical
        pitch = float(np.clip(pitch, -89.0, 89.0))
        distance = float(np.clip(distance, 0.25, 5.0))
    p.resetDebugVisualizerCamera(
        cameraDistance=distance,
        cameraYaw=yaw,
        cameraPitch=pitch,
        cameraTargetPosition=target.tolist(),
        physicsClientId=client_id,
    )


def keep_camera_interactive(
    client_id: int,
    state: CameraInputState,
    *,
    initial_distance: float,
    initial_yaw: float,
    initial_pitch: float,
    initial_target: tuple[float, float, float],
    hold_seconds: float | None,
) -> None:
    """Keep polling GUI input after physics playback has stopped."""
    deadline = None if hold_seconds is None else time.monotonic() + hold_seconds
    while not state.close_requested:
        if deadline is not None and time.monotonic() >= deadline:
            break
        if not p.isConnected(client_id):
            break
        try:
            update_camera_from_input(
                client_id,
                state,
                initial_distance=initial_distance,
                initial_yaw=initial_yaw,
                initial_pitch=initial_pitch,
                initial_target=initial_target,
            )
        except p.error:
            break
        time.sleep(1.0 / 240.0)
