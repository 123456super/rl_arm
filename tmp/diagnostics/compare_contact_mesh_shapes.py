"""Independent static queries: raw triangles versus single convex link hulls."""
import json
import numpy as np
import pybullet as p

from localize_five_collision_contacts import OUT, ROOT, RUN, mesh_assets, native

DESTINATION = RUN / "diagnostics/contact_geometry_shape_comparison.json"


def main():
    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)
    report = json.loads(OUT.read_text())
    assets = mesh_assets(ROOT / "assets/robots/universal_robots/ur_models/ur5.urdf")
    client = p.connect(p.DIRECT)
    bodies = {}
    try:
        for link, asset in assets.items():
            for kind, convex in (("collision_convex", True), ("collision_triangles", False), ("visual_triangles", False)):
                triangles = asset["collision" if kind.startswith("collision") else "visual"]["triangles"]
                vertices = np.unique(triangles.reshape(-1, 3), axis=0) if convex else triangles.reshape(-1, 3)
                options = {} if convex else {"indices": list(range(len(vertices))), "flags": p.GEOM_FORCE_CONCAVE_TRIMESH}
                shape = p.createCollisionShape(p.GEOM_MESH, vertices=vertices.tolist(), physicsClientId=client, **options)
                body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape, physicsClientId=client)
                bodies[link, kind] = body
        for case in report["cases"]:
            box = p.createCollisionShape(p.GEOM_BOX, halfExtents=case["obstacle_half_extents"], physicsClientId=client)
            obstacle = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=box,
                basePosition=case["obstacle_center"], baseOrientation=case["obstacle_quaternion"], physicsClientId=client)
            for snapshot in case["contacts"]:
                link = snapshot["link"]
                query = {}
                position, quaternion = snapshot["link_position_world"], snapshot["link_quaternion_world"]
                rotation = np.array(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)
                for kind in ("collision_convex", "collision_triangles", "visual_triangles"):
                    body = bodies[link, kind]
                    p.resetBasePositionAndOrientation(body, position, quaternion, physicsClientId=client)
                    for margin in (.001, 0.0):
                        p.changeDynamics(body, -1, collisionMargin=margin, physicsClientId=client)
                        if snapshot["kind"] == "plane":
                            # Plane/concave-mesh narrow phase isn't relied on: exact vertex support gives min z.
                            triangles = assets[link]["collision" if kind.startswith("collision") else "visual"]["triangles"]
                            world = triangles.reshape(-1, 3) @ rotation.T + position
                            gap = float(world[:, 2].min() - margin)
                            query[f"{kind}_margin_{margin}"] = {"distance_m": gap, "method": "exact_vertex_support_minus_margin"}
                        else:
                            points = p.getClosestPoints(body, obstacle, 1.5, physicsClientId=client)
                            if not points:
                                raise RuntimeError(f"no triangle/box results for {link}, {kind}")
                            closest = min(points, key=lambda point: point[8])
                            query[f"{kind}_margin_{margin}"] = {"distance_m": float(closest[8]),
                                "point_robot_world": closest[5], "point_obstacle_world": closest[6],
                                "query_points": len(points), "method": "bullet_independent_shape_query"}
                snapshot["independent_shape_queries"] = query
                if snapshot["moment"] == "first":
                    print(json.dumps({"seed": case["seed"], "step": snapshot["step"], "link": link,
                        "kind": snapshot["kind"], "gaps_mm": {k: v["distance_m"] * 1000 for k,v in query.items()}}), flush=True)
            p.removeBody(obstacle, physicsClientId=client)
    finally:
        p.disconnect(client)
    DESTINATION.write_text(json.dumps(report, default=native, indent=2), encoding="utf-8")
    print("saved", DESTINATION)


if __name__ == "__main__":
    main()
