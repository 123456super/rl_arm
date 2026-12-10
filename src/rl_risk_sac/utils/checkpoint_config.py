"""Read current archived weights without retaining retired experiment branches."""

from copy import deepcopy


def normalize_config(config):
    result = deepcopy(config)
    thesis, train = result["thesis"], result["train"]
    old = thesis.pop("generalization_scenes", None)
    if old:
        if old.get("enabled", False):
            raise ValueError("legacy generalization scene generation has been removed")
        if old.get("reference_checkpoint"):
            thesis.setdefault("scene_reference_checkpoint", old["reference_checkpoint"])
    old = train.pop("scene_prefetch", None)
    if old and old.get("enabled", False):
        raise ValueError(
            "legacy scene prefetch has been removed; use target_scene_prefetch"
        )
    thesis.pop("path_scene_base_validation", None)
    return result
