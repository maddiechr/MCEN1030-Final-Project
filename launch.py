"""Launch-site analysis: reachable inclinations, launch windows, lead time, phasing cost."""

from datetime import datetime
from datetime import timedelta
import numpy as np
import pandas as pd
from sgp4.api import jday
from configuration import (
    ASCENT_ARC_DEG,
    ASCENT_LOSS_KM_S,
    ASCENT_TIME_S,
    EARTH_RADIUS_KM,
    EARTH_ROT_RAD_S,
    INCLINATION_TOLERANCE_DEG,
    LAUNCH_LEAD_MAX_HOURS,
    LAUNCH_LEAD_MIN_HOURS,
    LAUNCH_SITES,
    MU,
    PHASING_WARN_KM_S,
    SIDEREAL_DEG_PER_DAY,
    SITE_LIMITS,
)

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

