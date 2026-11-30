"""Space debris net-placement project: minimum viable version.

What it does
  1. Loads debris orbits from live_space_debris.csv (Space-Track GP/OMM CSV).
  2. Predicts every object's position every few seconds for a short window,
     for several possible net RELEASE TIMES, using SGP4.
  3. For each release time, scores candidate circular net placements by how many
     debris paths cross the net, and compares them with RANDOM placements.
  4. Picks the best placement and sweeps the net radius.
  5. Finds the launch site that reaches the best placement's orbital plane most cheaply.
  6. Tracks the captured debris (plus a background sample) for 24+ hours.
  7. Saves CSV files, PNG plots, and a one-page HTML report (results_report.html).

Run:  python debris_net_mvp.py        (from VS Code or a terminal)
Install: python -m pip install numpy pandas sgp4 matplotlib
Frames: SGP4 outputs TEME coordinates (km, km/s), Earth-centered, roughly inertial.
Model limits are listed in the README text printed at the end of main().
"""

import base64
import html
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save PNGs without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sgp4 import omm
from sgp4.api import Satrec, SatrecArray, jday

# =============================================================================
# 1. SETTINGS (change these to experiment)
# =============================================================================
# Physics constants
MU = 398600.0                  # Earth's gravitational parameter, km^3/s^2
EARTH_RADIUS_KM = 6378.137     # equatorial radius, km
EARTH_ROT_RAD_S = 7.2921159e-5 # Earth's rotation rate, rad/s
SIDEREAL_DEG_PER_DAY = 360.98564736629  # GMST advance per solar day

# Debris selection
ALT_MIN_KM = 400
ALT_MAX_KM = 1200

# Time settings
FIXED_BASE_TIME = None         # e.g. "2026-11-18T12:00:00+00:00" for reproducible runs
START_DELAY_HOURS = 1          # first release time = base time + this
RELEASE_STEP_HOURS = 2         # spacing between candidate release times
N_RELEASES = 6                 # how many release times to test
WINDOW_SECONDS = 600           # net deployment window, seconds
STEP_SECONDS = 5               # time between predicted positions

# Net and search settings
NET_RADIUS_KM = 50             # development radius; real nets are far smaller (see sweep)
CANDIDATE_COUNT = 300          # object-based candidates (same objects at every release time)
BASELINE_COUNT = 300           # random-placement baseline candidates per release time
SWEEP_RADII_KM = [0.1, 0.5, 1, 5, 10, 25, 50, 100]
RANDOM_SEED = 0

# Launch model settings
ASCENT_LOSS_KM_S = 1.5         # gravity + drag losses, same for every site (ranking unaffected)
LAUNCH_LEAD_MIN_HOURS = 1      # shortest time between launch and net release
LAUNCH_LEAD_MAX_HOURS = 24     # longest time between launch and net release
ASCENT_TIME_S = 600            # time from liftoff to orbit insertion (assumption)
ASCENT_ARC_DEG = 15            # arc travelled along the orbit during ascent (assumption)
INCLINATION_TOLERANCE_DEG = 1.0  # published inclination limits are rounded; allow this much
PHASING_WARN_KM_S = 0.3        # the first-order phasing estimate is rough above this

# Output settings
SAVE_TRAJECTORIES = True       # debris_trajectories.csv is large (~100 MB); set False to skip

# Long tracking settings (separate from the short net window above)
TRACK_HOURS = 24               # how long to follow objects, starting at the best release time
TRACK_STEP_SECONDS = 60        # time between tracked positions
TRACK_SAMPLE_COUNT = 100       # background debris tracked in addition to the captured objects
TRACK_ALL = False              # True = track every retained object (saves .npz, not CSV)

INPUT_FILE = Path(__file__).resolve().parent / "live_space_debris.csv"
OUTPUT_DIR = Path(__file__).resolve().parent

# Launch sites: (name, latitude deg, longitude deg east)
LAUNCH_SITES = [
    ("Cape Canaveral (USA)", 28.5, -80.6),
    ("Vandenberg (USA)", 34.7, -120.6),
    ("Wallops (USA)", 37.9, -75.5),
    ("Kourou (French Guiana)", 5.2, -52.8),
    ("Baikonur (Kazakhstan)", 45.9, 63.3),
    ("Plesetsk (Russia)", 62.9, 40.6),
    ("Sriharikota (India)", 13.7, 80.2),
    ("Jiuquan (China)", 41.0, 100.3),
    ("Taiyuan (China)", 38.8, 111.6),
    ("Tanegashima (Japan)", 30.4, 131.0),
    ("Mahia (New Zealand)", -39.3, 177.9),
]


# Allowed launch inclinations per site: (min deg, max deg, status, note).
# Derived from published range-safety azimuth limits or stated inclination ranges.
# None means no numeric limit was found, so only the geometry limit (|lat| <= i <= 180-|lat|) applies.
SITE_LIMITS = {
    "Cape Canaveral (USA)": (28.5, 57.0, "published",
        "Historic Eastern Range azimuths 35-120 deg give 39-57 deg (Planetary Society; patent text). "
        "Southerly/polar launches have flown since 2020 with special range support (SLD 45, 2022)."),
    "Vandenberg (USA)": (56.0, 104.0, "published",
        "Azimuths 140-201 deg give 56-104 deg (patent text). Other sources list 70-104 or 51-145 deg."),
    "Plesetsk (Russia)": (62.8, 100.0, "partly verified",
        "63-83 deg is typical (David Darling); ESA describes Rockot serving polar and sun-synchronous orbits, "
        "so the upper limit is an assumption."),
    "Baikonur (Kazakhstan)": (49.0, 99.0, "published", "DLR lists minimum 49 and maximum 99 deg."),
    "Kourou (French Guiana)": (5.5, 100.5, "published",
        "Azimuth sector -10.5 to +91.5 deg (AIAA Ariane vehicle guide) gives about 5.5-100.5 deg."),
    "Mahia (New Zealand)": (39.0, 98.0, "published", "Rocket Lab: 39 deg through sun-synchronous."),
    "Wallops (USA)": (37.8, 55.0, "published",
        "Minotaur I user guide: Mid-Atlantic Regional Spaceport 37.8-55 deg (vehicle-specific)."),
    "Sriharikota (India)": (13.7, 80.0, "assumption",
        "Polar and sun-synchronous orbits need a dogleg (KeepTrack; Wikipedia); the 80 deg cut-off is an assumption."),
    "Jiuquan (China)": (None, None, "sso launches confirmed",
        "Sun-synchronous launches fly south (Spaceflight Now); numeric limits not found."),
    "Taiyuan (China)": (None, None, "sso launches confirmed",
        "Used mainly for sun-synchronous orbits (CGWIC; Wikipedia); numeric limits not found."),
    "Tanegashima (Japan)": (None, None, "unverified", "No limits found."),
}


# =============================================================================
# 2. DATA LOADING
# =============================================================================
def load_debris(path):
    """Read GP/OMM CSV, keep objects whose mean altitude is in the band, init SGP4."""
    satellites, metadata = [], []
    bad_parse = outside_band = 0
    parse_messages = []

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        for fields in omm.parse_csv(file):
            try:
                mean_motion = float(fields["MEAN_MOTION"])      # revolutions/day
                n = mean_motion * 2 * np.pi / 86400             # rad/s
                if n <= 0:
                    raise ValueError("Nonpositive mean motion")
                mean_alt = (MU / n**2) ** (1 / 3) - EARTH_RADIUS_KM
                if not (ALT_MIN_KM < mean_alt < ALT_MAX_KM):
                    outside_band += 1
                    continue

                sat = Satrec()
                omm.initialize(sat, fields)
                satellites.append(sat)
                metadata.append({
                    "id": fields["NORAD_CAT_ID"],
                    "name": fields.get("OBJECT_NAME", ""),
                    "epoch": fields.get("EPOCH", ""),
                    "inclination_deg": float(fields["INCLINATION"]),
                    "raan_deg": float(fields["RA_OF_ASC_NODE"]),
                    "eccentricity": float(fields["ECCENTRICITY"]),
                    "mean_motion": mean_motion,
                    "mean_alt_km": mean_alt,
                })
            except (ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
                bad_parse += 1
                if len(parse_messages) < 5:
                    parse_messages.append(str(exc))

    print(f"Loaded: {len(satellites)} | Outside altitude band: {outside_band} "
          f"| Parse failures: {bad_parse}")
    if parse_messages:
        print("Example parsing errors:", parse_messages)
    return satellites, pd.DataFrame(metadata)


# =============================================================================
# 3. PROPAGATION
# =============================================================================
def propagate(satellites, metadata, start_time, offsets):
    """Predict all objects at all times. r, v shape: (objects, times, 3), TEME, km and km/s."""
    jd0, fr0 = jday(start_time.year, start_time.month, start_time.day,
                    start_time.hour, start_time.minute,
                    start_time.second + start_time.microsecond / 1e6)
    jd = np.full(len(offsets), jd0)
    fr = fr0 + offsets / 86400.0

    errors, r, v = SatrecArray(satellites).sgp4(jd, fr)
    failed = (errors != 0).any(axis=1)
    codes = dict(Counter(errors[errors != 0].ravel().tolist()))

    alt_start = np.linalg.norm(r[:, 0, :], axis=1) - EARTH_RADIUS_KM
    keep = ((~failed) & np.isfinite(alt_start)
            & (alt_start > ALT_MIN_KM) & (alt_start < ALT_MAX_KM))
    print(f"  SGP4 failures: {int(failed.sum())} {codes} | retained: {int(keep.sum())}")
    return r[keep], v[keep], metadata.loc[keep].reset_index(drop=True)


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


# =============================================================================
# 6. LAUNCH SITE ANALYSIS (geometry model)
# =============================================================================
def plane_from_state(r_vec, v_vec):
    """Altitude, inclination, RAAN, and argument of latitude (degrees) of the orbit through a TEME state."""
    h = np.cross(r_vec, v_vec)
    h_hat = h / np.linalg.norm(h)
    incl = np.degrees(np.arccos(np.clip(h_hat[2], -1, 1)))
    raan_rad = np.arctan2(h_hat[0], -h_hat[1])
    node = np.array([np.cos(raan_rad), np.sin(raan_rad), 0.0])      # direction of the ascending node
    q_hat = np.cross(h_hat, node)                                   # in-plane, 90 deg ahead of the node
    u = np.degrees(np.arctan2(np.dot(r_vec, q_hat), np.dot(r_vec, node))) % 360
    alt = np.linalg.norm(r_vec) - EARTH_RADIUS_KM
    return alt, incl, np.degrees(raan_rad) % 360, u


def gmst_deg(time_utc):
    """Approximate Greenwich mean sidereal time in degrees."""
    jd, fr = jday(time_utc.year, time_utc.month, time_utc.day,
                  time_utc.hour, time_utc.minute, time_utc.second)
    return (280.46061837 + SIDEREAL_DEG_PER_DAY * ((jd - 2451545.0) + fr)) % 360


SIDEREAL_DAY_H = 24 * 360 / SIDEREAL_DEG_PER_DAY      # about 23.93 h


def ascent_cost(site, alt_km, incl_deg):
    """Ascent and plane-change delta-v plus launch geometry for one site and one target inclination."""
    name, lat_deg, lon_deg = site
    lat = np.radians(lat_deg)
    v_orb = np.sqrt(MU / (EARTH_RADIUS_KM + alt_km))

    # Reachable inclinations: geometry (|lat| to 180-|lat|), narrowed by published range limits.
    lo, hi = abs(lat_deg), 180 - abs(lat_deg)
    limits = SITE_LIMITS.get(name)
    if limits is None:
        status = "unverified (geometry only)"
    elif limits[0] is None:
        status = limits[2] + " (geometry only)"
    else:
        lo, hi = max(lo, limits[0]), min(hi, limits[1])
        status = limits[2]
    direct = (lo - INCLINATION_TOLERANCE_DEG) <= incl_deg <= (hi + INCLINATION_TOLERANCE_DEG)
    i_eff = float(incl_deg) if direct else float(np.clip(incl_deg, lo, hi))

    # Ascent delta-v with Earth's rotation credit; sin(azimuth) = cos(i) / cos(lat).
    sin_az = np.clip(np.cos(np.radians(i_eff)) / np.cos(lat), -1, 1)
    cos_az = np.sqrt(1 - sin_az**2)
    v_rot = EARTH_ROT_RAD_S * EARTH_RADIUS_KM * np.cos(lat)
    dv_ascent = np.hypot(v_orb * cos_az, v_orb * sin_az - v_rot) + ASCENT_LOSS_KM_S
    dv_plane = 2 * v_orb * np.sin(np.radians(abs(incl_deg - i_eff)) / 2)

    # Where the site sits in the launch plane, and its offset from the orbit's ascending node.
    sin_i = max(np.sin(np.radians(i_eff)), 1e-9)
    u = np.arcsin(np.clip(np.sin(lat) / sin_i, -1, 1))          # argument of latitude, northbound leg
    cos_i = np.cos(np.radians(i_eff))
    dlam = {"northbound": np.degrees(np.arctan2(cos_i * np.sin(u), np.cos(u))),
            "southbound": np.degrees(np.arctan2(cos_i * np.sin(u), -np.cos(u)))}
    return {"v_orb": v_orb, "direct": direct, "status": status, "i_eff": i_eff,
            "dv_ascent": dv_ascent, "dv_plane": dv_plane, "u": u, "dlam": dlam}


def launch_options(site, alt_km, incl_deg, raan_deg, u_net_deg, t_net, not_before):
    """Launch times for one site that deliver the net to its release point, with costs.

    A ground launch can only lift off when the site rotates through the net's orbital plane
    (twice per sidereal day, northbound and southbound). For each such window that falls
    LAUNCH_LEAD_MIN..MAX hours before the release (and not before `not_before`), estimate the
    phase gap along the orbit and the first-order delta-v to close it by coasting on a
    slightly different orbit: dv = v * (2/3) * gap / (n * T).
    """
    name, lat_deg, lon_deg = site
    a = ascent_cost(site, alt_km, incl_deg)
    n = np.sqrt(MU / (EARTH_RADIUS_KM + alt_km) ** 3)            # orbital rate, rad/s
    u_site = np.degrees(a["u"])
    legs = {"northbound": (a["dlam"]["northbound"], u_site),
            "southbound": (a["dlam"]["southbound"], 180 - u_site)}
    earliest = max(t_net - timedelta(hours=LAUNCH_LEAD_MAX_HOURS), not_before)
    latest = t_net - timedelta(hours=LAUNCH_LEAD_MIN_HOURS)
    g0 = gmst_deg(earliest)

    options = []
    for direction, (dlam, u_launch) in legs.items():
        wait_h = ((raan_deg + dlam - lon_deg - g0) % 360) / SIDEREAL_DEG_PER_DAY * 24
        t = earliest + timedelta(hours=wait_h)
        while t <= latest:
            lead_s = (t_net - t).total_seconds()
            coast_s = lead_s - ASCENT_TIME_S
            u_vehicle = u_launch + ASCENT_ARC_DEG + np.degrees(n * coast_s)   # payload position at release
            gap = (u_net_deg - u_vehicle + 180) % 360 - 180
            dv_phase = a["v_orb"] * (2 / 3) * abs(np.radians(gap)) / (n * coast_s)
            options.append({
                "direction": direction,
                "launch_utc": t.strftime("%Y-%m-%d %H:%M"),
                "lead_hours": round(lead_s / 3600, 2),
                "phase_gap_deg": round(float(gap), 1),
                "ascent_dv_km_s": round(float(a["dv_ascent"]), 3),
                "plane_change_dv_km_s": round(float(a["dv_plane"]), 3),
                "phasing_dv_km_s": round(float(dv_phase), 3),
                "total_dv_km_s": round(float(a["dv_ascent"] + a["dv_plane"] + dv_phase), 3),
                "phasing_estimate_rough": bool(dv_phase > PHASING_WARN_KM_S),
            })
            t += timedelta(hours=SIDEREAL_DAY_H)
    return options


def build_site_release_matrix(summaries, not_before):
    """One row per (release time, site): can it launch there, is there a window, and at what cost."""
    rows = []
    for s_ in summaries:
        t_net = datetime.fromisoformat(s_["net_time_utc"])
        for site in LAUNCH_SITES:
            a = ascent_cost(site, s_["net_alt_km"], s_["net_incl_deg"])
            opts = launch_options(site, s_["net_alt_km"], s_["net_incl_deg"], s_["net_raan_deg"],
                                  s_["net_u_deg"], t_net, not_before)
            row = {"release_time_utc": s_["release_time_utc"], "captures": s_["best_object_score"],
                   "site": site[0], "can_launch_directly": bool(a["direct"]),
                   "limits_status": a["status"], "launch_incl_deg": round(a["i_eff"], 2),
                   "has_window": bool(opts)}
            if opts:
                row.update(min(opts, key=lambda o: o["total_dv_km_s"]))
            rows.append(row)
    return pd.DataFrame(rows)


def recommend_launch(matrix_df):
    """Best (site, release) pair: most captures among sites that can launch directly and have a window."""
    ok = matrix_df[matrix_df["can_launch_directly"] & matrix_df["has_window"]]
    if ok.empty:
        return None
    return ok.sort_values(["captures", "total_dv_km_s"], ascending=[False, True]).iloc[0].to_dict()


# =============================================================================
# 6B. LONG-TERM TRACKING (24+ hours)
# =============================================================================
def _gmst_vec(jd, fr):
    """Approximate Greenwich mean sidereal time (degrees) for arrays of Julian dates."""
    return (280.46061837 + SIDEREAL_DEG_PER_DAY * ((jd - 2451545.0) + fr)) % 360


def track_objects(sat_by_id, ids, start_time, hours, step_s):
    """Propagate chosen objects over a long span. Returns positions (N, T, 3) float32, TEME km.

    Objects are processed in chunks so memory stays small. Objects whose SGP4 run fails
    at any step (for example because they decay) are set to NaN and flagged in `failed`.
    """
    offsets = np.arange(0, hours * 3600 + 1, step_s)
    jd0, fr0 = jday(start_time.year, start_time.month, start_time.day,
                    start_time.hour, start_time.minute,
                    start_time.second + start_time.microsecond / 1e6)
    jd = np.full(len(offsets), jd0)
    fr = fr0 + offsets / 86400.0

    sats = [sat_by_id[i] for i in ids]
    pos = np.empty((len(sats), len(offsets), 3), dtype=np.float32)
    failed = np.zeros(len(sats), dtype=bool)
    for lo in range(0, len(sats), 1000):
        errors, r, _ = SatrecArray(sats[lo:lo + 1000]).sgp4(jd, fr)
        pos[lo:lo + 1000] = r
        failed[lo:lo + 1000] = (errors != 0).any(axis=1)
    pos[failed] = np.nan
    return pos, offsets, jd, fr, failed


def _break_at_wrap(lon, lat):
    """Insert NaN where longitude jumps across +/-180 so map lines don't cross the plot."""
    idx = np.where(np.abs(np.diff(lon)) > 180)[0] + 1
    return np.insert(lon, idx, np.nan), np.insert(lat, idx, np.nan)


def run_tracking(sat_by_id, meta, mask, best_row, start_time):
    """Follow the best net's captured objects (plus a background sample) for TRACK_HOURS."""
    rng = np.random.default_rng(RANDOM_SEED + 1)
    captured_ids = meta.loc[mask, "id"].tolist()
    captured_set = set(captured_ids)
    if TRACK_ALL:
        ids = meta["id"].tolist()
    else:
        others = [i for i in meta["id"] if i not in captured_set]
        sample = rng.choice(others, size=min(TRACK_SAMPLE_COUNT, len(others)), replace=False).tolist()
        ids = captured_ids + sample
    ids_arr = np.array(ids)
    group = np.where(np.isin(ids_arr, captured_ids), "captured", "background")

    print(f"\n=== {TRACK_HOURS}-HOUR TRACKING ===")
    print(f"Tracking {len(ids)} objects ({len(captured_ids)} captured) from {start_time.isoformat()} "
          f"to {(start_time + timedelta(hours=TRACK_HOURS)).isoformat()}")
    pos, offsets, jd, fr, failed = track_objects(sat_by_id, ids, start_time, TRACK_HOURS, TRACK_STEP_SECONDS)
    print(f"SGP4 failures during tracking: {int(failed.sum())} "
          f"({int((failed & (group == 'captured')).sum())} of the captured objects)")

    # TEME -> Earth-fixed (rotate by sidereal time), then latitude/longitude/altitude.
    theta = np.radians(_gmst_vec(jd, fr))
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    r_norm = np.sqrt(x * x + y * y + z * z)
    x_ecef = x * np.cos(theta) + y * np.sin(theta)
    y_ecef = -x * np.sin(theta) + y * np.cos(theta)
    lat = np.degrees(np.arcsin(z / r_norm))      # geocentric latitude, fine for plotting
    lon = np.degrees(np.arctan2(y_ecef, x_ecef))
    alt = r_norm - EARTH_RADIUS_KM

    # ---- save tracked positions ----
    N, T = len(ids), len(offsets)
    if TRACK_ALL:
        np.savez_compressed(OUTPUT_DIR / "tracked_positions_all.npz", ids=ids_arr,
                            offsets_s=offsets, positions_km=pos)
        print("Saved tracked_positions_all.npz (all objects, TEME km)")
    else:
        times = [(start_time + timedelta(seconds=float(s))).isoformat() for s in offsets]
        names = meta.set_index("id")["name"].loc[ids].to_numpy()
        pd.DataFrame({
            "id": np.repeat(ids_arr, T), "name": np.repeat(names, T),
            "group": np.repeat(group, T), "time_utc": np.tile(times, N),
            "x_km": x.ravel(), "y_km": y.ravel(), "z_km": z.ravel(),
            "lat_deg": lat.ravel(), "lon_deg": lon.ravel(), "alt_km": alt.ravel(),
        }).to_csv(OUTPUT_DIR / "tracked_trajectories_long.csv", index=False)
        print("Saved tracked_trajectories_long.csv", (N * T, 10))

    # ---- how fast does the captured cloud spread out? ----
    ref_i = int(np.flatnonzero(ids_arr == str(best_row["id"]))[0])
    cap_idx = [i for i in np.flatnonzero(group == "captured") if i != ref_i]
    hours = offsets / 3600.0
    if cap_idx:
        dist = np.linalg.norm(pos[cap_idx] - pos[ref_i], axis=2)      # (n_captured, T), km
        spread = pd.DataFrame({
            "hours_after_release": hours,
            "median_distance_km": np.nanmedian(dist, axis=0),
            "max_distance_km": np.nanmax(dist, axis=0),
            "objects_still_tracked": np.sum(np.isfinite(dist), axis=0),
        })
        spread.to_csv(OUTPUT_DIR / "cloud_spread_over_time.csv", index=False)
        for h in (0, 6, 12, 24):
            if h <= TRACK_HOURS:
                row = spread.iloc[int(np.argmin(np.abs(hours - h)))]
                print(f"  +{h:>2} h: median distance of captured objects from the reference "
                      f"{row['median_distance_km']:.0f} km")

    make_tracking_plots(pos, group, lat, lon, alt, hours, ref_i, cap_idx, TRACK_STEP_SECONDS)


def make_tracking_plots(pos, group, lat, lon, alt, hours, ref_i, cap_idx, step_s):
    # 7. Ground track of the reference object, with the captured cloud at release and +6 h
    fig, ax = plt.subplots(figsize=(10, 5))
    n6 = min(len(hours) - 1, int(6 * 3600 / step_s))
    lon_line, lat_line = _break_at_wrap(lon[ref_i, :n6 + 1], lat[ref_i, :n6 + 1])
    ax.plot(lon_line, lat_line, color="gray", lw=0.8, label="reference object, first 6 h")
    ax.scatter(lon[cap_idx + [ref_i], 0], lat[cap_idx + [ref_i], 0], s=14, color="C0", label="captured, at release")
    ax.scatter(lon[cap_idx + [ref_i], n6], lat[cap_idx + [ref_i], n6], s=14, color="C3",
               label=f"captured, +{hours[n6]:.0f} h")
    ax.set(xlim=(-180, 180), ylim=(-90, 90), xlabel="Longitude (deg)", ylabel="Latitude (deg)",
           title="Captured debris: where it is at release and later")
    ax.legend(loc="lower left", fontsize=8)
    fig.savefig(OUTPUT_DIR / "plot_7_ground_tracks.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    if cap_idx:
        # 8. How the captured cloud spreads out over time
        dist = np.linalg.norm(pos[cap_idx] - pos[ref_i], axis=2)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(hours, np.nanmedian(dist, axis=0), label="median distance from reference")
        ax.plot(hours, np.nanmax(dist, axis=0), label="maximum distance")
        ax.set(xlabel="Hours after release", ylabel="Distance (km)", yscale="symlog",
               title="Captured cloud spreading over time")
        ax.legend()
        fig.savefig(OUTPUT_DIR / "plot_8_cloud_spread.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # 9. Altitude of captured objects over time (is anything decaying?)
        fig, ax = plt.subplots(figsize=(8, 5))
        for i in cap_idx[:30]:
            ax.plot(hours, alt[i], lw=0.6, alpha=0.7)
        ax.set(xlabel="Hours after release", ylabel="Altitude (km)",
               title="Altitude of captured objects (up to 30 shown)")
        fig.savefig(OUTPUT_DIR / "plot_9_captured_altitude.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print("Saved tracking plots (plot_7 ... plot_9).")


# =============================================================================
# 7. OUTPUT FILES
# =============================================================================
def save_state_csvs(positions, velocities, meta, start_time, offsets):
    """Snapshot at the release time, and (optionally) the full time series."""
    snapshot = meta.copy()
    snapshot["time_utc"] = start_time.isoformat()
    for i, axis in enumerate("xyz"):
        snapshot[f"{axis}_km"] = positions[:, 0, i]
        snapshot[f"v{axis}_km_s"] = velocities[:, 0, i]
    snapshot["alt_km"] = np.linalg.norm(positions[:, 0, :], axis=1) - EARTH_RADIUS_KM
    snapshot.to_csv(OUTPUT_DIR / "future_debris_positions.csv", index=False)
    print("Saved future_debris_positions.csv", snapshot.shape)

    if SAVE_TRAJECTORIES:
        count, steps = positions.shape[:2]
        times = [(start_time + timedelta(seconds=float(s))).isoformat() for s in offsets]
        pd.DataFrame({
            "id": np.repeat(meta["id"].to_numpy(), steps),
            "name": np.repeat(meta["name"].to_numpy(), steps),
            "time_utc": np.tile(times, count),
            "x_km": positions[:, :, 0].ravel(), "y_km": positions[:, :, 1].ravel(),
            "z_km": positions[:, :, 2].ravel(),
            "vx_km_s": velocities[:, :, 0].ravel(), "vy_km_s": velocities[:, :, 1].ravel(),
            "vz_km_s": velocities[:, :, 2].ravel(),
        }).to_csv(OUTPUT_DIR / "debris_trajectories.csv", index=False)
        print("Saved debris_trajectories.csv", (count * steps, 9))


def make_plots(meta, positions, all_cands, release_df, sweep_df, launch_df,
               best_row, best_center, best_normal, mask, best_release_iso):
    mid = positions.shape[1] // 2

    # 1. Where the debris is, and where the best net sits
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(meta["inclination_deg"], meta["mean_alt_km"], s=2, alpha=0.3, label="debris")
    ax.scatter(best_row["inclination_deg"], best_row["mean_alt_km"], s=220, marker="*",
               color="red", label="best net")
    ax.set(xlabel="Inclination (deg)", ylabel="Mean altitude (km)",
           title="Debris population and best net location")
    ax.legend()
    fig.savefig(OUTPUT_DIR / "plot_1_alt_vs_inclination.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Search vs random baseline (best release time)
    at_best = all_cands[all_cands.release_time_utc == best_release_iso]
    obj = at_best[at_best.candidate_type == "object"]["others_captured"]
    rnd = at_best[at_best.candidate_type == "random"]["others_captured"]
    bins = np.arange(0, max(obj.max(), rnd.max()) + 2)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(rnd, bins=bins, alpha=0.6, label="random placements (baseline)")
    ax.hist(obj, bins=bins, alpha=0.6, label="object-based placements (search)")
    ax.set(xlabel=f"Other objects captured (R = {NET_RADIUS_KM} km)",
           ylabel="Number of placements", title="Search vs random baseline")
    ax.set_yscale("log")
    ax.legend()
    fig.savefig(OUTPUT_DIR / "plot_2_search_vs_baseline.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Capture count vs net radius
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sweep_df["radius_km"], sweep_df["best_placement"], "o-", label="best placement")
    ax.plot(sweep_df["radius_km"], sweep_df["median_placement"], "o-", label="median placement")
    ax.set(xlabel="Net radius (km)", ylabel="Other objects captured",
           title="Capture count vs net radius", xscale="log")
    ax.legend()
    fig.savefig(OUTPUT_DIR / "plot_3_radius_sweep.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Release-time search
    labels = [t[11:16] for t in release_df["release_time_utc"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(labels, release_df["best_object_score"], "o-", label="best object-based")
    ax.plot(labels, release_df["best_random_score"], "o--", label="best random")
    ax.set(xlabel="Release time (UTC, HH:MM)", ylabel="Best other-objects-captured",
           title="Best capture count by release time")
    ax.legend()
    fig.savefig(OUTPUT_DIR / "plot_4_release_time.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Top-down view of the best net (2D slice of a 3D scene: illustration only)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(positions[:, mid, 0], positions[:, mid, 1], s=1, alpha=0.3)
    ax.scatter(positions[mask, mid, 0], positions[mask, mid, 1], s=15, color="red", label="captured")
    ax.scatter(*best_center[:2], s=150, marker="x", color="black", label="net center")
    ax.set(aspect="equal", xlabel="TEME x (km)", ylabel="TEME y (km)",
           title="Best net (top-down projection)")
    ax.legend()
    fig.savefig(OUTPUT_DIR / "plot_5_net_view.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. Launch sites by total delta-v
    ranked = launch_df.dropna(subset=["total_dv_km_s"]).sort_values("total_dv_km_s", ascending=False)
    colors = ["C0" if d else "C1" for d in ranked["can_launch_directly"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(ranked["site"], ranked["total_dv_km_s"], color=colors)
    ax.set(xlabel="Total delta-v incl. phasing (km/s)  [blue = can launch directly, orange = needs plane change]",
           title="Launch options for the best net (sites with a window before release)")
    fig.savefig(OUTPUT_DIR / "plot_6_launch_sites.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved 6 plots (plot_1 ... plot_6).")


# =============================================================================
# 7B. HTML REPORT
# =============================================================================
REPORT_FIGURES = [
    ("plot_1_alt_vs_inclination.png", "Where the debris is",
     "Each dot is one tracked debris object, by orbit altitude and inclination. The star marks the reference object of the best net."),
    ("plot_2_search_vs_baseline.png", "Search versus random placements",
     "Nets placed on real debris compared with nets placed at random. A log scale is used because high scores are rare."),
    ("plot_3_radius_sweep.png", "Effect of net size",
     "Objects captured as the net radius changes, for the best placement and a typical one."),
    ("plot_4_release_time.png", "Effect of release time",
     "Best capture count at each release time tested."),
    ("plot_5_net_view.png", "Best net, top-down",
     "A two-dimensional slice of a three-dimensional scene, shown for illustration only."),
    ("plot_6_launch_sites.png", "Launch site comparison",
     "Total delta-v to reach the best net orbit. Blue bars reach the inclination directly; orange bars need a plane change."),
    ("plot_7_ground_tracks.png", "Captured debris over time",
     "Ground track of the reference object, with the captured objects at release and later."),
    ("plot_8_cloud_spread.png", "How the cloud spreads",
     "Distance of the captured objects from the reference object as time passes."),
    ("plot_9_captured_altitude.png", "Altitude over time",
     "Altitude of the captured objects across the tracking period."),
]

_REPORT_CSS = """
:root{--bg:#f6f6f3;--card:#ffffff;--text:#1c1c1a;--muted:#6a6a64;--line:#e3e3dd;--accent:#1f4fd8}
@media (prefers-color-scheme:dark){:root{--bg:#131416;--card:#1b1d20;--text:#ececea;--muted:#9b9b94;--line:#2b2e33;--accent:#7ea3ff}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;line-height:1.5}
main{max-width:1100px;margin:0 auto;padding:40px 20px 64px}
h1{font-size:2rem;margin:0 0 4px;letter-spacing:-.02em}
h2{font-size:1.25rem;margin:44px 0 14px;letter-spacing:-.01em}
.sub{color:var(--muted);margin:0 0 28px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px}
.card .label{font-size:.75rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
.card .value{font-size:1.5rem;font-weight:650;margin:6px 0 4px;line-height:1.2}
.card .note{font-size:.85rem;color:var(--muted)}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:20px}
figure{margin:0;background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden}
figure .img{background:#fff;padding:8px}
figure img{width:100%;height:auto;display:block}
figcaption{padding:12px 16px;font-size:.9rem;color:var(--muted)}
figcaption strong{color:var(--text)}
.table-wrap{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:12px}
table.data{border-collapse:collapse;width:100%;font-size:.9rem}
table.data th,table.data td{padding:9px 12px;text-align:left;white-space:nowrap}
table.data th{color:var(--muted);font-weight:600;border-bottom:1px solid var(--line);font-size:.78rem;text-transform:uppercase;letter-spacing:.05em}
table.data td{border-bottom:1px solid var(--line)}
table.data tr:last-child td{border-bottom:0}
.note-box{background:var(--card);border:1px solid var(--line);border-left:3px solid var(--accent);padding:12px 16px;border-radius:8px;margin:14px 0;color:var(--muted);font-size:.9rem}
ul.limits{color:var(--muted);padding-left:20px}
@media (max-width:520px){.figs{grid-template-columns:1fr}}
"""


def _html_table(df):
    """DataFrame -> styled HTML table (values are escaped)."""
    table = df.to_html(index=False, border=0, classes="data", escape=True,
                       float_format=lambda v: f"{v:,.2f}", na_rep="")
    return '<div class="table-wrap">' + table + "</div>"


def _card(label, value, note):
    return ('<div class="card"><div class="label">' + html.escape(label) + '</div>'
            '<div class="value">' + html.escape(value) + '</div>'
            '<div class="note">' + html.escape(note) + "</div></div>")


def make_report(release_df, sweep_df, launch_df, all_cands, best_row, best_release_iso,
                target, base_time, recommended):
    """Write results_report.html: one self-contained page (plots embedded) that opens in any browser."""
    alt, incl, raan = target
    at_best = all_cands[all_cands.release_time_utc == best_release_iso]
    rnd = at_best[at_best.candidate_type == "random"]["others_captured"]
    n_direct = int(launch_df["can_launch_directly"].sum())

    cards = "".join([
        _card("Other objects captured", f"{int(best_row['others_captured'])}",
              f"best placement, net radius {NET_RADIUS_KM} km"),
        _card("Random placements", f"{rnd.median():.0f} median, {rnd.max():.0f} max",
              "same radius and release time"),
        _card("Best release time", best_release_iso[:16].replace("T", " ") + " UTC",
              f"best of {len(release_df)} tested"),
        _card("Target orbit", f"{alt:.0f} km, {incl:.1f} deg", f"RAAN {raan:.1f} deg (TEME frame)"),
        (_card("Recommended launch", str(recommended["site"]),
               f"lift off {recommended['launch_utc']} UTC, {recommended['lead_hours']:.1f} h before release; "
               f"{n_direct} of {len(launch_df)} sites can launch to this inclination directly")
         if recommended else
         _card("Recommended launch", "No feasible site",
               "no site can launch directly to this orbit with a window before release")),
        _card("Reference object", str(best_row["name"]), f"NORAD ID {best_row['id']}"),
    ])

    figures = []
    for fname, title, caption in REPORT_FIGURES:
        path = OUTPUT_DIR / fname
        if path.is_file():
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            figures.append(
                '<figure><div class="img"><img alt="' + html.escape(title) + '" src="data:image/png;base64,'
                + data + '"></div><figcaption><strong>' + html.escape(title) + ".</strong> "
                + html.escape(caption) + "</figcaption></figure>")

    rel = release_df[["release_time_utc", "objects_retained", "best_object_score", "median_object_score",
                      "best_random_score", "median_random_score"]].copy()
    rel["release_time_utc"] = rel["release_time_utc"].str[:16].str.replace("T", " ")
    rel.columns = ["Release time (UTC)", "Objects tracked", "Best search score", "Median search score",
                   "Best random score", "Median random score"]
    sweep = sweep_df.copy()
    sweep.columns = ["Net radius (km)", "Best placement", "Median placement"]

    launch = launch_df[["rank", "site", "can_launch_directly", "limits_status", "launch_utc",
                        "lead_hours", "total_dv_km_s"]].copy()
    launch["can_launch_directly"] = launch["can_launch_directly"].map({True: "Yes", False: "No"})
    launch[["launch_utc", "lead_hours", "total_dv_km_s"]] = launch[["launch_utc", "lead_hours", "total_dv_km_s"]].astype(object).fillna("no window")
    launch.columns = ["Rank", "Site", "Can launch directly", "Launch limits", "Launch time (UTC)",
                      "Lead time (h)", "Delta-v incl. phasing (km/s)"]

    spread_html = ""
    spread_path = OUTPUT_DIR / "cloud_spread_over_time.csv"
    if spread_path.is_file():
        sp = pd.read_csv(spread_path)
        picks = sorted({int(np.argmin(np.abs(sp["hours_after_release"] - h)))
                        for h in (0, 6, 12, 24) if h <= sp["hours_after_release"].max()})
        sp = sp.iloc[picks]
        sp.columns = ["Hours after release", "Median distance (km)", "Maximum distance (km)",
                      "Objects still tracked"]
        spread_html = "<h2>Captured cloud over time</h2>" + _html_table(sp)

    settings = pd.DataFrame([
        ("Altitude band", f"{ALT_MIN_KM} to {ALT_MAX_KM} km"),
        ("Net radius", f"{NET_RADIUS_KM} km (development value; see the sweep for realistic sizes)"),
        ("Release times", f"{N_RELEASES} releases, every {RELEASE_STEP_HOURS} h, first {START_DELAY_HOURS} h after the run start"),
        ("Window per release", f"{WINDOW_SECONDS} s with a position every {STEP_SECONDS} s"),
        ("Search candidates", f"{CANDIDATE_COUNT} real objects, reused at every release time"),
        ("Random baseline", f"{BASELINE_COUNT} random placements per release time"),
        ("Long tracking", f"{TRACK_HOURS} h with a position every {TRACK_STEP_SECONDS} s"),
        ("Run started", base_time.strftime("%Y-%m-%d %H:%M UTC")),
    ], columns=["Setting", "Value"])

    page = "".join([
        '<!doctype html><html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Debris net placement results</title><style>", _REPORT_CSS, "</style></head><body><main>",
        "<h1>Debris net placement results</h1>",
        '<p class="sub">Where to place a net to catch the most tracked debris, and which launch site reaches it. '
        "Generated " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC") + ".</p>",
        '<div class="cards">', cards, "</div>",
        '<div class="note-box">Counts are other debris objects whose predicted path crosses the net disc during the '
        "release window. Positions come from SGP4 and carry kilometer-level error, so treat counts as estimates. "
        "Nets placed on real debris are compared with random placements to show the result is not just chance.</div>",
        "<h2>Figures</h2>", '<div class="figs">', "".join(figures), "</div>",
        "<h2>Release times</h2>", _html_table(rel),
        "<h2>Net size sweep</h2>", _html_table(sweep),
        "<h2>Launch sites</h2>", _html_table(launch),
        '<div class="note-box">Sites that can launch directly to the net orbit are listed first. Launch limits come from '
        "published sources where found; geometry only means no limits were found. Delta-v includes a first-order "
        "estimate of the phasing burn needed to reach the release point on time.</div>",
        spread_html,
        "<h2>Settings used</h2>", _html_table(settings),
        "<h2>Model limits</h2>",
        '<ul class="limits"><li>The net is a static disc; no net dynamics, mass, or capture mechanics are modeled.</li>'
        "<li>Closing speed between debris and net is ignored.</li>"
        "<li>Only tracked objects are included (roughly 10 cm and larger).</li>"
        "<li>Launch analysis uses published inclination limits where found, a first-order phasing estimate, and assumed "
        "ascent time and arc. It ignores plane drift, vehicle performance, and weather.</li>"
        "<li>Search candidates sit on real debris, which favors occupied space; compare with the random baseline.</li></ul>",
        "</main></body></html>",
    ])
    (OUTPUT_DIR / "results_report.html").write_text(page, encoding="utf-8")
    print("Saved results_report.html (open it in a web browser)")


# =============================================================================
# 8. MAIN
# =============================================================================
def main():
    run_self_tests()
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(f"Missing input file: {INPUT_FILE}")

    satellites, metadata = load_debris(INPUT_FILE)
    if not satellites:
        print("No valid debris objects in the selected altitude band.")
        return

    base_time = (datetime.fromisoformat(FIXED_BASE_TIME) if FIXED_BASE_TIME
                 else datetime.now(timezone.utc))
    if base_time.tzinfo is None:                       # treat a time without a zone as UTC
        base_time = base_time.replace(tzinfo=timezone.utc)
    rng = np.random.default_rng(RANDOM_SEED)
    candidate_ids = rng.choice(metadata["id"].to_numpy(),
                               size=min(CANDIDATE_COUNT, len(metadata)), replace=False)

    # ---- search over release times ----
    summaries, cand_frames, best_state = [], [], None
    for k in range(N_RELEASES):
        start = base_time + timedelta(hours=START_DELAY_HOURS + k * RELEASE_STEP_HOURS)
        result = evaluate_release(satellites, metadata, start, candidate_ids, rng)
        if result is None:
            continue
        summary, cands, positions, velocities, meta = result
        summaries.append(summary)
        cand_frames.append(cands)
        if best_state is None or summary["best_object_score"] > best_state["summary"]["best_object_score"]:
            best_state = {"summary": summary, "cands": cands, "positions": positions,
                          "velocities": velocities, "meta": meta, "start": start}
    if best_state is None:
        print("No release time produced usable data.")
        return

    release_df = pd.DataFrame(summaries)
    release_df.to_csv(OUTPUT_DIR / "release_time_summary.csv", index=False)
    all_cands = pd.concat(cand_frames, ignore_index=True)

    ranked = all_cands.sort_values("others_captured", ascending=False).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))
    ranked.to_csv(OUTPUT_DIR / "net_candidate_scores.csv", index=False)

    # ---- best placement (object-based search candidates only) ----
    positions, velocities, meta = best_state["positions"], best_state["velocities"], best_state["meta"]
    offsets = np.arange(0, WINDOW_SECONDS + 1, STEP_SECONDS)
    mid = positions.shape[1] // 2
    best_release_iso = best_state["start"].isoformat()
    objs = best_state["cands"][best_state["cands"].candidate_type == "object"]
    best_row = objs.loc[objs["others_captured"].idxmax()]
    k_best = int(best_row["meta_index"])
    best_center = best_row[["cx", "cy", "cz"]].to_numpy(dtype=float)
    best_normal = best_row[["nx", "ny", "nz"]].to_numpy(dtype=float)
    mask = hits(positions, best_center, best_normal, NET_RADIUS_KM)

    print("\n=== BEST NET PLACEMENT ===")
    print(f"Release time: {best_release_iso}")
    print(f"Reference object: {best_row['name']} (id {best_row['id']}), "
          f"alt {best_row['mean_alt_km']:.0f} km, incl {best_row['inclination_deg']:.1f} deg")
    print(f"Captures {int(best_row['others_captured'])} other objects at R = {NET_RADIUS_KM} km")
    meta[mask][["id", "name", "mean_alt_km", "inclination_deg", "raan_deg"]].to_csv(
        OUTPUT_DIR / "best_net_captured.csv", index=False)

    # ---- radius sweep ----
    median_row = objs.iloc[(objs["others_captured"] - objs["others_captured"].median()).abs().argmin()]
    sweep_df = pd.DataFrame({
        "radius_km": SWEEP_RADII_KM,
        "best_placement": radius_sweep(positions, best_center, best_normal, True),
        "median_placement": radius_sweep(positions, median_row[["cx", "cy", "cz"]].to_numpy(dtype=float),
                                         median_row[["nx", "ny", "nz"]].to_numpy(dtype=float), True),
    })
    sweep_df.to_csv(OUTPUT_DIR / "radius_sweep.csv", index=False)
    print("\nRadius sweep:\n", sweep_df.to_string(index=False))

    # ---- launch sites: which site can deliver the net to each release, and when to lift off ----
    alt, incl, raan, _ = plane_from_state(positions[k_best, mid], velocities[k_best, mid])
    print(f"\nTarget orbit plane: alt {alt:.0f} km, incl {incl:.2f} deg, RAAN {raan:.2f} deg (TEME)")
    matrix_df = build_site_release_matrix(summaries, base_time)
    matrix_df.to_csv(OUTPUT_DIR / "site_release_matrix.csv", index=False)
    launch_df = matrix_df[matrix_df["release_time_utc"] == best_release_iso].copy()
    launch_df = launch_df.sort_values(["can_launch_directly", "has_window", "total_dv_km_s"],
                                      ascending=[False, False, True]).reset_index(drop=True)
    launch_df.insert(0, "rank", np.arange(1, len(launch_df) + 1))
    launch_df.to_csv(OUTPUT_DIR / "launch_site_ranking.csv", index=False)
    show_cols = ["rank", "site", "can_launch_directly", "limits_status", "launch_utc", "lead_hours",
                 "phase_gap_deg", "total_dv_km_s"]
    print("\nLaunch options for the best release time:\n", launch_df[show_cols].to_string(index=False))
    recommended = recommend_launch(matrix_df)
    if recommended:
        print(f"\nRecommended launch: {recommended['site']} at {recommended['launch_utc']} UTC "
              f"({recommended['lead_hours']:.1f} h before the {recommended['release_time_utc'][:16]} UTC release, "
              f"{recommended['captures']} objects captured, delta-v {recommended['total_dv_km_s']:.2f} km/s)")
    else:
        print("\nNo site can launch directly to the net orbit with a window before release.")

    # ---- 24+ hour tracking of the captured objects ----
    run_tracking(dict(zip(metadata["id"], satellites)), meta, mask, best_row, best_state["start"])

    # ---- save everything else ----
    save_state_csvs(positions, velocities, meta, best_state["start"], offsets)
    make_plots(meta, positions, all_cands, release_df, sweep_df, launch_df,
               best_row, best_center, best_normal, mask, best_release_iso)
    make_report(release_df, sweep_df, launch_df, all_cands, best_row, best_release_iso,
                (alt, incl, raan), base_time, recommended)

    with (OUTPUT_DIR / "run_settings.json").open("w") as f:
        json.dump({
            "base_time_utc": base_time.isoformat(),
            "input_file_modified_utc": datetime.fromtimestamp(
                INPUT_FILE.stat().st_mtime, timezone.utc).isoformat(),
            "net_radius_km": NET_RADIUS_KM, "altitude_band_km": [ALT_MIN_KM, ALT_MAX_KM],
            "n_releases": N_RELEASES, "release_step_hours": RELEASE_STEP_HOURS,
            "window_seconds": WINDOW_SECONDS, "step_seconds": STEP_SECONDS,
            "candidate_count": CANDIDATE_COUNT, "baseline_count": BASELINE_COUNT,
            "random_seed": RANDOM_SEED, "best_release_time_utc": best_release_iso,
            "track_hours": TRACK_HOURS, "track_step_seconds": TRACK_STEP_SECONDS,
            "track_sample_count": TRACK_SAMPLE_COUNT, "track_all": TRACK_ALL,
        }, f, indent=2)

    print("\nFinished. Output files are in:", OUTPUT_DIR)
    print("Model limits: static net (no motion/dynamics); TEME frame; kilometer-level SGP4 error; "
          "closing speed ignored; launch model uses published inclination limits where found and a "
          "first-order phasing estimate, with assumed ascent time and arc (no J2 drift, vehicle "
          "performance, or weather); object-based candidates are biased toward occupied space, so "
          "compare with the random baseline.")


if __name__ == "__main__":
    main()