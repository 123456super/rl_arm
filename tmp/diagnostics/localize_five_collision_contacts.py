"""Replay saved policy without changes; localize physical contacts against meshes/proxies.

Diagnostic only. Writes a new report and figures, never changes training geometry.
"""
from copy import deepcopy
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as p
from scipy.spatial import ConvexHull
import torch

from analyze_five_collision_commands import CHECKPOINT, ROOT, RUN, SEEDS, native
from rl_risk_sac.algorithms.thesis_ppo import ThesisPPOAgent
from rl_risk_sac.envs.thesis_homotopy_env_reduced_observation import ThesisHomotopyEnv

sys.path.insert(0, str(ROOT / "scripts/core"))
from calibrate_ur5_envelopes import _binary_stl_vertices, _parse_vector, _rotation_rpy

OUT = RUN / "diagnostics/contact_geometry_localization.json"
NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


def dae_triangles(path):
    """Read the actual triangulated UR visual assets, including node transforms."""
    root = ET.parse(path).getroot()
    assert root.find("c:asset/c:unit", NS).get("meter") == "1"
    assert root.findtext("c:asset/c:up_axis", namespaces=NS) == "Z_UP"
    geometries = {}
    for geometry in root.findall("c:library_geometries/c:geometry", NS):
        mesh = geometry.find("c:mesh", NS)
        sources = {}
        for source in mesh.findall("c:source", NS):
            array = np.fromstring(source.findtext("c:float_array", namespaces=NS), sep=" ")
            accessor = source.find("c:technique_common/c:accessor", NS)
            sources[source.get("id")] = array.reshape(-1, int(accessor.get("stride", "1")))
        vertices = {
            v.get("id"): v.find("c:input[@semantic='POSITION']", NS).get("source")[1:]
            for v in mesh.findall("c:vertices", NS)
        }
        groups = []
        for triangles in mesh.findall("c:triangles", NS):
            inputs = triangles.findall("c:input", NS)
            stride = max(int(item.get("offset", "0")) for item in inputs) + 1
            vertex = next(item for item in inputs if item.get("semantic") == "VERTEX")
            indices = np.fromstring(triangles.findtext("c:p", namespaces=NS), sep=" ", dtype=int)
            indices = indices.reshape(-1, stride)[:, int(vertex.get("offset", "0"))]
            group = sources[vertices[vertex.get("source")[1:]]][indices, :3].reshape(-1, 3, 3)
            assert len(group) == int(triangles.get("count"))
            groups.append(group)
        geometries[geometry.get("id")] = np.concatenate(groups)
    groups = []
    for node in root.findall("c:library_visual_scenes/c:visual_scene/c:node", NS):
        matrix = np.fromstring(node.findtext("c:matrix", namespaces=NS), sep=" ").reshape(4, 4)
        assert np.allclose(matrix[3], [0, 0, 0, 1]), "unexpected projective scene transform"
        assert not node.findall("c:node", NS), "nested scene nodes unsupported"
        for instance in node.findall("c:instance_geometry", NS):
            groups.append(geometries[instance.get("url")[1:]] @ matrix[:3, :3].T + matrix[:3, 3])
    return np.concatenate(groups)


def mesh_assets(urdf):
    assets = {}
    for link in ET.parse(urdf).getroot().findall("link"):
        record = {}
        for kind in ("collision", "visual"):
            element = link.find(kind)
            if element is None:
                continue
            mesh = element.find("geometry/mesh")
            if mesh is None:
                continue
            path = (urdf.parent / mesh.get("filename")).resolve()
            origin = element.find("origin")
            rotation = _rotation_rpy(_parse_vector(None if origin is None else origin.get("rpy")))
            offset = np.asarray(_parse_vector(None if origin is None else origin.get("xyz")))
            scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            raw = _binary_stl_vertices(path).reshape(-1, 3, 3) if kind == "collision" else dae_triangles(path)
            triangles = raw * scale @ rotation.T + offset
            record[kind] = {"file": str(path), "triangles": triangles}
        if record:
            unique = np.unique(record["collision"]["triangles"].reshape(-1, 3), axis=0)
            hull = ConvexHull(unique)
            record["hull"] = {"triangles": unique[hull.simplices], "equations": hull.equations}
            assets[link.get("name")] = record
    return assets


def closest_triangle_point(point, triangles):
    """Exact point-to-triangle-surface distance (not nearest vertex)."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    normal2 = np.einsum("ij,ij->i", normal, normal)
    projection = point - normal * (np.einsum("ij,ij->i", point - a, normal)
                                 / np.maximum(normal2, 1e-30))[:, None]
    ap = projection - a
    d00 = np.einsum("ij,ij->i", ab, ab)
    d01 = np.einsum("ij,ij->i", ab, ac)
    d11 = np.einsum("ij,ij->i", ac, ac)
    d20 = np.einsum("ij,ij->i", ap, ab)
    d21 = np.einsum("ij,ij->i", ap, ac)
    denominator = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    inside = (v >= -1e-10) & (w >= -1e-10) & (v + w <= 1 + 1e-10) & (normal2 > 1e-25)
    candidates = [projection]
    for start, end in ((a, b), (b, c), (c, a)):
        delta = end - start
        t = np.clip(np.einsum("ij,ij->i", point - start, delta)
                    / np.maximum(np.einsum("ij,ij->i", delta, delta), 1e-30), 0, 1)
        candidates.append(start + t[:, None] * delta)
    distances = np.stack([np.linalg.norm(candidate - point, axis=1) for candidate in candidates])
    distances[0, ~inside] = np.inf
    flat = np.argmin(distances)
    candidate, triangle = np.unravel_index(flat, distances.shape)
    return float(distances[candidate, triangle]), candidates[candidate][triangle], int(triangle)


def capture(env, point, step, substep, authority):
    link = int(point[3])
    names = {value: name for name, value in env._link_name_to_id.items()}
    state = p.getLinkState(env.robot_id, link, computeForwardKinematics=True, physicsClientId=env.client_id)
    return {
        "step": step, "substep": substep, "residual_authority": authority,
        "link": names[link], "link_id": link,
        "kind": "obstacle" if int(point[2]) in env._obstacle_body_ids else "plane",
        "distance_m": float(point[8]), "normal_force_n": float(point[9]),
        "point_robot_world": point[5], "point_other_world": point[6], "normal_on_other": point[7],
        "link_position_world": state[4], "link_quaternion_world": state[5],
        "com_position_world": state[0], "com_quaternion_world": state[1],
        "q": env.robot.joint_state_exact()[0],
        "envelopes": [vars(envelope).copy() for envelope in env.robot.envelopes()],
        "envelope_obstacle_gaps_m": env._obstacle_geometries()[0].distances,
        "envelope_plane_gaps_m": env._plane_link_clearances(),
    }


def analyze_snapshot(snapshot, assets, env):
    link_assets = assets[snapshot["link"]]
    rotation = np.array(p.getMatrixFromQuaternion(snapshot["link_quaternion_world"])).reshape(3, 3)
    position = np.array(snapshot["link_position_world"])
    point = np.array(snapshot["point_robot_world"])
    local = (point - position) @ rotation
    snapshot["point_robot_link_local"] = local
    errors = {}
    for kind in ("collision", "visual", "hull"):
        distance, nearest, triangle = closest_triangle_point(local, link_assets[kind]["triangles"])
        errors[kind] = {"surface_distance_m": distance, "nearest_local": nearest,
                        "nearest_world": position + nearest @ rotation.T, "triangle": triangle}
    snapshot["contact_to_surfaces"] = errors
    hull = link_assets["hull"]
    snapshot["max_collision_hull_halfspace_m"] = float(np.max(hull["equations"][:, :3] @ local + hull["equations"][:, 3]))
    from rl_risk_sac.robots.ur5_envelopes import EnvelopeState
    envelopes = [EnvelopeState(**{**spec, "start": np.array(spec["start"]), "end": np.array(spec["end"])})
                 for spec in snapshot["envelopes"]]
    for name, position_world in (("contact", point),
                                 ("nearest_collision_surface", errors["collision"]["nearest_world"]),
                                 ("nearest_visual_surface", errors["visual"]["nearest_world"])):
        gaps = np.array([e.point_signed_distances(position_world[None])[0] for e in envelopes])
        snapshot[name + "_to_envelope_signed_m"] = gaps
    return snapshot


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    # Unit checks for the distance calculation used below.
    triangle = np.array([[[0., 0, 0], [1., 0, 0], [0., 1, 0]]])
    assert abs(closest_triangle_point(np.array([.2, .2, 1]), triangle)[0] - 1) < 1e-12
    assert abs(closest_triangle_point(np.array([1., 1, 0]), triangle)[0] - np.sqrt(.5)) < 1e-12
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    config = deepcopy(payload["config"])
    config["device"] = "cpu"; config["device_selection"]["print_summary"] = False
    assets = mesh_assets((ROOT / config["robot"]["urdf"]).resolve())
    env = ThesisHomotopyEnv(config)
    agent = ThesisPPOAgent(env.observation_space.shape[0], 6, config)
    agent.load_state_dict(payload["agent"])
    original_collision = env._collision_events
    active = False; step = 0; substep = 0; authority = 1.0
    captured = {}; case = None

    def traced_collision():
        nonlocal substep
        result = original_collision()
        if active:
            substep += 1
            points = p.getContactPoints(bodyA=env.robot_id, physicsClientId=env.client_id)
            for point in points:
                link, body = int(point[3]), int(point[2])
                if float(point[8]) > 0 or link not in env._collision_link_ids:
                    continue
                kind = "obstacle" if body in env._obstacle_body_ids else "plane" if body == env.mounting_plane_id else None
                if kind is None or (kind == "plane" and link in env._mounting_plane_ignored_link_ids):
                    continue
                key = (kind, link)
                old = captured.get(key)
                # First, deepest and last contact for each physical link; no extra simulation queries for unchanged records.
                if old is None:
                    item = capture(env, point, step, substep, authority)
                    captured[key] = {"first": item, "deepest": item, "last": item}
                else:
                    if point[8] < old["deepest"]["distance_m"]:
                        old["deepest"] = capture(env, point, step, substep, authority)
                    # At most one update per decision, to keep diagnostic geometry queries cheap.
                    if step != old["last"]["step"]:
                        old["last"] = capture(env, point, step, substep, authority)
        return result

    env._collision_events = traced_collision
    report = {"checkpoint": str(CHECKPOINT), "policy_batch_size": 16,
              "residual_cutoff_m": .025, "cases": [], "mesh_metadata": {}}
    try:
        for seed in SEEDS:
            env.configure_episode("static", terminate_on_success=False)
            obs, info = env.reset(seed=seed)
            case = {"seed": seed, "layout": info["obstacle_layout"], "goal": env.goal_position.copy(),
                    "obstacle_center": env.obstacle_position.copy(), "obstacle_half_extents": env.obstacle_half_extents.copy(),
                    "obstacle_quaternion": env.obstacle_quaternion.copy(), "contacts": []}
            captured = {}; goal_error = float(info["goal_error_norm"]); total = 0.
            for step in range(1, env.horizon + 1):
                batch = np.repeat(obs[None], 16, axis=0)
                base = agent.predict_base_actions(batch)[0]
                context = env.residual_safety_context(base)
                actions, _, _, policy = agent.act_for_deployment(
                    batch, np.full(16, goal_error, dtype=np.float32),
                    residual_safety_context=np.repeat(context[None], 16, axis=0),
                    residual_cutoff_position_m=.025,
                )
                authority = float(policy["residual_authority"][0]); substep = 0; active = True
                try:
                    obs, reward, _, terminated, truncated, info = env.step(actions[0], base_clearance_changes=context)
                finally:
                    active = False
                total += reward
                goal_error = float(info["next_rho_position"])
                if terminated or truncated:
                    break
            case["environment_return"] = total
            for key, snapshots in captured.items():
                for moment, snapshot in snapshots.items():
                    snapshot = deepcopy(snapshot); snapshot["moment"] = moment
                    analyze_snapshot(snapshot, assets, env)
                    case["contacts"].append(snapshot)
                    if moment == "first":
                        print(json.dumps({"seed": seed, "step": snapshot["step"], "link": snapshot["link"],
                            "kind": snapshot["kind"], "local_mm": (snapshot["point_robot_link_local"]*1000).tolist(),
                            "surface_distances_mm": {k: v["surface_distance_m"]*1000 for k,v in snapshot["contact_to_surfaces"].items()},
                            "proxy_point_gap_mm": float(min(snapshot["contact_to_envelope_signed_m"]))*1000}, ensure_ascii=False), flush=True)
            report["cases"].append(case)
        for name, asset in assets.items():
            if name not in env._link_name_to_id:
                continue
            link = env._link_name_to_id[name]
            sim = p.getMeshData(env.robot_id, link, flags=p.MESH_DATA_SIMULATION_MESH, physicsClientId=env.client_id)
            dyn = p.getDynamicsInfo(env.robot_id, link, physicsClientId=env.client_id)
            # Simulation vertices are in the COM/inertial frame, not the URDF link frame.
            inertial_rotation = np.array(p.getMatrixFromQuaternion(dyn[4])).reshape(3, 3)
            sim_link = np.array(sim[1]) @ inertial_rotation.T + dyn[3]
            source = asset["collision"]["triangles"].reshape(-1, 3)
            diff = np.linalg.norm(sim_link[:, None] - source[None], axis=2).min(axis=1)
            report["mesh_metadata"][name] = {"collision_file": asset["collision"]["file"],
                "visual_file": asset["visual"]["file"], "collision_triangles": len(asset["collision"]["triangles"]),
                "visual_triangles": len(asset["visual"]["triangles"]), "simulation_mesh_vertices": len(sim_link),
                "simulation_vertex_max_distance_to_stl_vertices_m": float(diff.max()),
                "bullet_collision_margin_m": dyn[11]}
    finally:
        env.close()
    OUT.write_text(json.dumps(report, default=native, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
