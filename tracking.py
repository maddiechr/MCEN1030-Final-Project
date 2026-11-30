
"""Follow captured objects for 24+ hours."""

from datetime import timedelta
import numpy as np
import pandas as pd
from sgp4.api import SatrecArray
from sgp4.api import jday
from configuration import (
    EARTH_RADIUS_KM,
    OUTPUT_DIR,
    RANDOM_SEED,
    SIDEREAL_DEG_PER_DAY,
    TRACK_ALL,
    TRACK_HOURS,
    TRACK_SAMPLE_COUNT,
    TRACK_STEP_SECONDS,
)
import matplotlib
matplotlib.use("Agg")  # save PNGs without opening windows
import matplotlib.pyplot as plt# =============================================================================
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