"""Sample mesh and hull surfaces against proxies at actual first-contact poses."""
import json
import numpy as np
import pybullet as p

from localize_five_collision_contacts import ROOT, RUN, mesh_assets, native
from rl_risk_sac.robots.ur5_envelopes import EnvelopeState

SOURCE = RUN / "diagnostics/contact_geometry_shape_comparison.json"
DESTINATION = RUN / "diagnostics/contact_geometry_surface_audit.json"


def main():
    if DESTINATION.exists():
        raise FileExistsError(DESTINATION)
    report = json.loads(SOURCE.read_text())
    assets = mesh_assets(ROOT / "assets/robots/universal_robots/ur_models/ur5.urdf")
    rows = []
    for case in report["cases"]:
        for snapshot in case["contacts"]:
            if snapshot["moment"] != "first":
                continue
            rotation = np.array(p.getMatrixFromQuaternion(snapshot["link_quaternion_world"])).reshape(3, 3)
            position = np.array(snapshot["link_position_world"])
            envelopes = [EnvelopeState(**{**item, "start": np.array(item["start"]), "end": np.array(item["end"])})
                         for item in snapshot["envelopes"]]
            row = {"seed": case["seed"], "step": snapshot["step"], "link": snapshot["link"], "surfaces": {}}
            for kind in ("collision", "visual", "hull"):
                triangles = assets[snapshot["link"]][kind]["triangles"]
                samples = np.concatenate((triangles.reshape(-1, 3), triangles.mean(axis=1),
                    (triangles[:, 0] + triangles[:, 1]) / 2,
                    (triangles[:, 0] + triangles[:, 2]) / 2,
                    (triangles[:, 1] + triangles[:, 2]) / 2))
                world = samples @ rotation.T + position
                signed = np.stack([e.point_signed_distances(world) for e in envelopes])
                union = signed.min(axis=0)
                worst = int(union.argmax())
                row["surfaces"][kind] = {"sample_count": len(samples),
                    "outside_sample_count": int((union > 1e-6).sum()),
                    "worst_uncovered_m": float(max(union[worst], 0)),
                    "worst_point_local": samples[worst], "nearest_envelope": int(signed[:, worst].argmin()) + 1}
            rows.append(row)
            print(json.dumps({"seed": row["seed"], "step": row["step"], "link": row["link"],
                "max_uncovered_mm": {kind: item["worst_uncovered_m"] * 1000 for kind,item in row["surfaces"].items()}}), flush=True)
    DESTINATION.write_text(json.dumps({"method": "vertices + edge midpoints + triangle centroids; sampled, not a proof of enclosure",
        "rows": rows}, default=native, indent=2), encoding="utf-8")
    print("saved", DESTINATION)


if __name__ == "__main__":
    main()
