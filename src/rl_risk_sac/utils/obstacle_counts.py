"""Count distributions for one moving obstacle plus static scene context."""
import numpy as np

def hybrid_static_count_distribution(thesis):
    raw=thesis.get('hybrid_static_obstacle_count_probabilities')
    slots=int(thesis['observation']['obstacle_set']['max_obstacles'])
    if raw is None:
        # Preserve the historical fixed-count contract and RNG stream.
        count=int(thesis['hybrid_static_obstacle_count'])
        if not 1 <= count < slots:
            raise ValueError('hybrid_static_obstacle_count must leave room for one dynamic obstacle')
        return np.array([count],dtype=np.int64),np.array([1.],dtype=np.float64)
    if not isinstance(raw,dict) or not raw:
        raise ValueError('hybrid_static_obstacle_count_probabilities must be a nonempty mapping')
    capacity=slots-1-int(thesis['reference_ppo']['mounting_plane']['enabled'])
    items=[]
    for key,value in raw.items():
        count=int(key);weight=float(value)
        minimum = 0 if thesis.get('generalization_scenes', {}).get('enabled', False) else 1
        if isinstance(key,bool) or float(key)!=count or not minimum<=count<=capacity:
            raise ValueError('hybrid static counts must leave room for the dynamic obstacle and mounting plane')
        if not np.isfinite(weight) or weight<0:
            raise ValueError('hybrid static count probabilities must be finite and nonnegative')
        if weight>0:items.append((count,weight))
    if not items:
        raise ValueError('hybrid static count probabilities need positive mass')
    items.sort()
    counts=np.array([k for k,v in items],dtype=np.int64)
    weights=np.array([v for k,v in items],dtype=np.float64)
    return counts,weights/weights.sum()
def dynamic_obstacle_count(thesis):
    """Fixed count for all-moving scenes; retain the legacy single mover."""
    raw = thesis.get("dynamic_obstacle_count", 1)
    capacity = int(thesis["observation"]["obstacle_set"]["max_obstacles"]) - int(
        thesis["reference_ppo"]["mounting_plane"]["enabled"])
    if isinstance(raw, bool) or int(raw) != raw or not 1 <= int(raw) <= capacity:
        raise ValueError("dynamic_obstacle_count must be an integer within obstacle capacity")
    return int(raw)


def dynamic_active_count(thesis):
    count = dynamic_obstacle_count(thesis)
    raw = thesis.get("dynamic_active_count", count)
    if isinstance(raw, bool) or int(raw) != raw or int(raw) not in {1, count}:
        raise ValueError("dynamic_active_count must be one or dynamic_obstacle_count")
    if int(raw) < count and not thesis.get("dynamic_composition_pairing", False):
        raise ValueError("partial dynamic_active_count requires dynamic_composition_pairing")
    return int(raw)


