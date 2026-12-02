#!/usr/bin/env python3
"""Audit the shared eight-envelope union against the physical URDF meshes."""
from __future__ import annotations

import argparse
import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from rl_risk_sac.simulation import mujoco_backend as p

from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv
from rl_risk_sac.utils.config import load_config
from rl_risk_sac.robots.ur5_envelopes import COLLISION_LINK_NAMES


ROOT = Path(__file__).resolve().parents[2]


def _binary_stl_vertices(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"invalid STL: {path}")
    triangles = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * triangles:
        raise ValueError(f"only binary STL is supported: {path}")
    vertices = np.empty((triangles * 3, 3), dtype=np.float64)
    for index in range(triangles):
        values = struct.unpack_from("<12fH", data, 84 + 50 * index)
        vertices[index * 3:(index + 1) * 3] = np.asarray(
            values[3:12], dtype=np.float64
        ).reshape(3, 3)
    return vertices


def _rotation_rpy(rpy: tuple[float, float, float]) -> np.ndarray:
    roll, pitch, yaw = rpy
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.asarray([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _parse_vector(text: str | None) -> tuple[float, float, float]:
    if text is None:
        return 0.0, 0.0, 0.0
    values = tuple(float(value) for value in text.split())
    if len(values) != 3:
        raise ValueError(f"expected three-vector, got {text!r}")
    return values


def _collision_meshes(urdf: Path) -> dict[str, tuple[Path, np.ndarray, np.ndarray]]:
    root = ET.parse(urdf).getroot()
    meshes: dict[str, tuple[Path, np.ndarray, np.ndarray]] = {}
    for link in root.findall("link"):
        collision = link.find("collision")
        if collision is None:
            continue
        geometry = collision.find("geometry")
        mesh = None if geometry is None else geometry.find("mesh")
        if mesh is None or mesh.get("filename") is None:
            continue
        origin = collision.find("origin")
        xyz = _parse_vector(None if origin is None else origin.get("xyz"))
        rpy = _parse_vector(None if origin is None else origin.get("rpy"))
        meshes[str(link.get("name"))] = (
            (urdf.parent / str(mesh.get("filename"))).resolve(),
            np.asarray(xyz, dtype=np.float64),
            _rotation_rpy(rpy),
        )
    return meshes


def _triangle_surface_samples(vertices: np.ndarray) -> np.ndarray:
    triangles = vertices.reshape(-1, 3, 3)
    return np.concatenate((
        vertices, 0.5 * (triangles[:, 0] + triangles[:, 1]),
        0.5 * (triangles[:, 1] + triangles[:, 2]),
        0.5 * (triangles[:, 2] + triangles[:, 0]), triangles.mean(axis=1),
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/paper_full.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--strict", action="store_true", help="Fail if any sampled mesh point is uncovered.")
    args = parser.parse_args()
    path = args.config if args.config.is_absolute() else ROOT / args.config
    config = load_config(path)
    config["device"] = "cpu"
    config["device_selection"]["print_summary"] = False
    env = ThesisHomotopyEnv(config)
    try:
        env._initialize_world()
        env._set_joint_state(env.fixed_initial_joint_positions)
        envelopes = env.robot.envelopes()
        meshes = _collision_meshes((ROOT / config["robot"]["urdf"]).resolve())
        report = {"envelope_count": len(envelopes), "envelope_ids": [e.name for e in envelopes], "links": {}}
        for link_name in COLLISION_LINK_NAMES:
            mesh, origin, rotation = meshes[link_name]
            local = _binary_stl_vertices(mesh) @ rotation.T + origin
            state = p.getLinkState(
                env.robot_id, env._link_name_to_id[link_name],
                computeForwardKinematics=True, physicsClientId=env.client_id,
            )
            world = _triangle_surface_samples(local) @ np.array(
                p.getMatrixFromQuaternion(state[5])
            ).reshape(3, 3).T + state[4]
            signed = np.min(np.stack([
                e.point_signed_distances(world) for e in envelopes
            ]), axis=0)
            report["links"][link_name] = {
                "surface_sample_count": len(world),
                "outside_sample_count": int(np.count_nonzero(signed > 1e-9)),
                "worst_uncovered_m": float(max(signed.max(), 0.0)),
                "encloses_sampled_surface": bool(signed.max() <= 1e-9),
            }
    finally:
        env.close()
    result = json.dumps(report, ensure_ascii=False, indent=2)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    if args.strict and any(not item["encloses_sampled_surface"] for item in report["links"].values()):
        raise SystemExit("the tuned envelopes do not enclose every physical-mesh sample")


if __name__ == "__main__":
    main()
