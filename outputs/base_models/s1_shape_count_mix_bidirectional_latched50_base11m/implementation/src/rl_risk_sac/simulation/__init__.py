"""MuJoCo simulation backend for training, evaluation and visualization."""

from importlib.metadata import version
import warnings

SIMULATION_VERSION = version("mujoco")


def simulation_metadata(config):
    return {
        "backend": "mujoco",
        "version": SIMULATION_VERSION,
        "physics_dt": float(config["thesis"]["physics_dt"]),
        "settings": dict(config["thesis"].get("mujoco", {})),
        "mesh_collision": "convex_hull",
    }


def warn_checkpoint_engine(payload):
    source = payload.get("config", {}).get("thesis", {}).get("simulation_backend", "pybullet")
    if source != "mujoco":
        warnings.warn(
            f"Loading {source} checkpoint weights into MuJoCo: network weights are reusable, "
            "but dynamics, contact geometry and scene sampling differ. This is not an exact "
            "continuation; previous evaluation scores must be revalidated.",
            RuntimeWarning, stacklevel=2,
        )
