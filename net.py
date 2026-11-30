"""Net hit test, net placement search, radius sweep, and the self-test."""

from datetime import timedelta
import numpy as np
import pandas as pd
from configuration import (
    ALT_MAX_KM,
    ALT_MIN_KM,
    BASELINE_COUNT,
    EARTH_RADIUS_KM,
    NET_RADIUS_KM,
    STEP_SECONDS,
    SWEEP_RADII_KM,
    WINDOW_SECONDS,
)
from data import (
    propagate,
)
from launch import (
    plane_from_state,
)
# =============================================================================
# 4. NET INTERSECTION TEST (+ self-tests)
# =============================================================================
def hits(positions, center, normal, radius_km):
    """Which objects' paths cross a static circular net disc?

    positions: (N, T, 3). center: (3,). normal: unit (3,). Returns bool array (N,).
    Tests path SEGMENTS between time samples (not just points), so fast objects
    can't skip over the net between samples.
    """
    d = (positions - center) @ normal          # signed distance to the net's plane
    d0, d1 = d[:, :-1], d[:, 1:]
    obj, seg = np.nonzero((d0 * d1) <= 0)      # segments that span the plane
    out = np.zeros(len(positions), dtype=bool)
    if obj.size == 0:
        return out

    a, b = d0[obj, seg], d1[obj, seg]
    denom = a - b
    frac = np.divide(a, denom, out=np.zeros_like(a), where=np.abs(denom) > 1e-12)
    p0, p1 = positions[obj, seg], positions[obj, seg + 1]
    crossing_point = p0 + frac[:, None] * (p1 - p0)
    inside = np.linalg.norm(crossing_point - center, axis=1) <= radius_km
    out[obj[inside]] = True
    return out


def run_self_tests():
    """Synthetic cases with known answers. Raises AssertionError if hits() is wrong."""
    T = 11
    t = np.linspace(-5, 5, T)
    objs = np.zeros((5, T, 3))
    objs[0, :, 0] = t                                  # straight through center -> hit
    objs[1, :, 0] = t; objs[1, :, 1] = 10              # crosses plane 10 km off-center -> miss
    objs[2, :, 0] = 3; objs[2, :, 1] = t               # moves parallel to plane -> miss
    objs[3, :, 0] = np.linspace(-10, -1, T)            # stops before the plane -> miss
    objs[4, :, 0] = np.array([-500.0] + [0] * 9 + [500.0])  # fast: sparse samples, still a hit
    objs[4, 1:-1, 0] = np.linspace(-400, 400, T - 2)
    objs[4, :, 1] = 0
    result = hits(objs, np.zeros(3), np.array([1.0, 0, 0]), 5.0)
    expected = np.array([True, False, False, False, True])
    assert (result == expected).all(), f"hits() self-test failed: {result} vs {expected}"
    print("Self-test passed: hits() handles hit, off-center miss, parallel, short, fast cases.")


# =============================================================================
# 5. NET PLACEMENT SEARCH (one release time)
# =============================================================================
def _unit(vec):
    return vec / np.linalg.norm(vec, axis=-1, keepdims=True)


def evaluate_release(satellites, metadata, start_time, candidate_ids, rng):
    """Propagate for one release time and score object-based and random-baseline nets."""
    print(f"Release time {start_time.isoformat()}")
    offsets = np.arange(0, WINDOW_SECONDS + 1, STEP_SECONDS)
    positions, velocities, meta = propagate(satellites, metadata, start_time, offsets)
    if len(positions) == 0:
        return None
    mid = positions.shape[1] // 2
    release_iso = start_time.isoformat()
    rows = []

    # Search candidates: net centered on a real object at mid-window, facing along its motion.
    for k in np.flatnonzero(meta["id"].isin(candidate_ids).to_numpy()):
        center = positions[k, mid]
        normal = _unit(velocities[k, mid])
        captured = int(hits(positions, center, normal, NET_RADIUS_KM).sum())
        rows.append({
            "candidate_type": "object", "meta_index": int(k),
            "id": meta.at[k, "id"], "name": meta.at[k, "name"],
            "mean_alt_km": meta.at[k, "mean_alt_km"],
            "inclination_deg": meta.at[k, "inclination_deg"],
            "captured": captured, "others_captured": max(captured - 1, 0),  # minus the reference object
            "cx": center[0], "cy": center[1], "cz": center[2],
            "nx": normal[0], "ny": normal[1], "nz": normal[2],
            "release_time_utc": release_iso,
        })

    # Baseline: random point in the altitude band, random orientation.
    for _ in range(BASELINE_COUNT):
        direction = _unit(rng.normal(size=3))
        radius = EARTH_RADIUS_KM + rng.uniform(ALT_MIN_KM, ALT_MAX_KM)
        center = direction * radius
        normal = _unit(rng.normal(size=3))
        captured = int(hits(positions, center, normal, NET_RADIUS_KM).sum())
        rows.append({
            "candidate_type": "random", "meta_index": -1, "id": "", "name": "",
            "mean_alt_km": radius - EARTH_RADIUS_KM, "inclination_deg": np.nan,
            "captured": captured, "others_captured": captured,
            "cx": center[0], "cy": center[1], "cz": center[2],
            "nx": normal[0], "ny": normal[1], "nz": normal[2],
            "release_time_utc": release_iso,
        })

    cands = pd.DataFrame(rows)
    obj = cands[cands.candidate_type == "object"]["others_captured"]
    rnd = cands[cands.candidate_type == "random"]["others_captured"]
    # Orbit of the best net at the middle of the window (needed for the launch analysis).
    k_net = int(cands.loc[obj.idxmax(), "meta_index"])
    net_alt, net_incl, net_raan, net_u = plane_from_state(positions[k_net, mid], velocities[k_net, mid])
    summary = {
        "release_time_utc": release_iso,
        "objects_retained": len(positions),
        "best_object_score": int(obj.max()), "median_object_score": float(obj.median()),
        "best_random_score": int(rnd.max()), "median_random_score": float(rnd.median()),
        "net_time_utc": (start_time + timedelta(seconds=mid * STEP_SECONDS)).isoformat(),
        "net_alt_km": float(net_alt), "net_incl_deg": float(net_incl),
        "net_raan_deg": float(net_raan), "net_u_deg": float(net_u),
    }
    print(f"  object-based: max {summary['best_object_score']}, median {summary['median_object_score']:.1f}"
          f" | random: max {summary['best_random_score']}, median {summary['median_random_score']:.1f}")
    return summary, cands, positions, velocities, meta


def radius_sweep(positions, center, normal, is_object):
    """Others captured by one placement as the net radius changes."""
    return [max(int(hits(positions, center, normal, R).sum()) - (1 if is_object else 0), 0)
            for R in SWEEP_RADII_KM]