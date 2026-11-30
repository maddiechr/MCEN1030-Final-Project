"""Measure how SGP4 prediction error grows with time since an element set's epoch.

Idea: an element set is accurate right at its own epoch. For one object with two element
sets (older A, newer B), predict A forward to B's epoch and compare with B's position at
its own epoch. The distance is the prediction error after (epoch B - epoch A) hours.

Input: one or more CSVs of element sets. Any mix works, as long as some objects appear
with several different EPOCH values:
    python src/sgp4_error.py data/space_debris_history_7d.csv          (from download.py --history)
    python src/sgp4_error.py data/old.csv data/new.csv                 (two separate downloads)

Outputs (in outputs/): sgp4_error_pairs.csv, sgp4_error_summary.csv, sgp4_error_growth.png
"""

import argparse
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")  # save PNGs without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sgp4 import omm
from sgp4.api import Satrec, jday

from configuration import ALT_MAX_KM, ALT_MIN_KM, EARTH_RADIUS_KM, MU, NET_RADIUS_KM, OUTPUT_DIR, RANDOM_SEED

GAP_EDGES_H = [0, 6, 12, 24, 48, 72, 120, 168, 240, 336, 100000]


def parse_epoch(text):
    text = text.strip().replace("Z", "")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        dt = datetime.fromisoformat(text[:26])
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def load_sets(paths):
    """Return {object id: [(epoch, Satrec), ...]} sorted by epoch, inside the altitude band."""
    sets, seen = {}, set()
    for path in paths:
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            for fields in omm.parse_csv(f):
                try:
                    n = float(fields["MEAN_MOTION"]) * 2 * np.pi / 86400
                    alt = (MU / n**2) ** (1 / 3) - EARTH_RADIUS_KM
                    if not (ALT_MIN_KM < alt < ALT_MAX_KM):
                        continue
                    key = (fields["NORAD_CAT_ID"], fields["EPOCH"])
                    if key in seen:
                        continue
                    seen.add(key)
                    sat = Satrec()
                    omm.initialize(sat, fields)
                    sets.setdefault(fields["NORAD_CAT_ID"], []).append((parse_epoch(fields["EPOCH"]), sat))
                except (KeyError, ValueError, ZeroDivisionError):
                    continue
    for k in sets:
        sets[k].sort(key=lambda item: item[0])
    return {k: v for k, v in sets.items() if len(v) >= 2}


def jd_fr(dt):
    return jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second + dt.microsecond / 1e6)


def compute_pairs(sets, max_gap_days, max_pairs, rng):
    pairs = [(k, i, j) for k, v in sets.items() for i in range(len(v)) for j in range(i + 1, len(v))]
    print(f"Objects with 2+ element sets: {len(sets)} | candidate pairs: {len(pairs)}")
    if len(pairs) > max_pairs:
        keep = rng.choice(len(pairs), size=max_pairs, replace=False)
        pairs = [pairs[x] for x in sorted(keep)]
    rows = []
    for k, i, j in pairs:
        (ep_a, sat_a), (ep_b, sat_b) = sets[k][i], sets[k][j]
        gap_h = (ep_b - ep_a).total_seconds() / 3600
        if gap_h < 0.25 or gap_h > max_gap_days * 24:
            continue
        jd, fr = jd_fr(ep_b)
        e1, r_pred, _ = sat_a.sgp4(jd, fr)
        e2, r_true, v_true = sat_b.sgp4(jd, fr)
        if e1 != 0 or e2 != 0:
            continue
        r_pred, r_true, v_true = map(np.asarray, (r_pred, r_true, v_true))
        d = r_pred - r_true
        r_hat = r_true / np.linalg.norm(r_true)
        n_hat = np.cross(r_true, v_true)
        n_hat /= np.linalg.norm(n_hat)
        t_hat = np.cross(n_hat, r_hat)
        rows.append({"id": k, "gap_hours": gap_h, "error_km": float(np.linalg.norm(d)),
                     "radial_km": float(d @ r_hat), "along_track_km": float(d @ t_hat),
                     "cross_track_km": float(d @ n_hat), "epoch_old": ep_a.isoformat(),
                     "epoch_new": ep_b.isoformat()})
    return pd.DataFrame(rows)


def summarize(df):
    df = df.copy()
    df["gap_bin"] = pd.cut(df["gap_hours"], GAP_EDGES_H, right=False)
    g = df.groupby("gap_bin", observed=True)
    out = pd.DataFrame({
        "pairs": g.size(),
        "median_error_km": g["error_km"].median(),
        "p95_error_km": g["error_km"].quantile(0.95),
        "max_error_km": g["error_km"].max(),
        "median_along_track_km": g["along_track_km"].apply(lambda s: s.abs().median()),
        "median_radial_km": g["radial_km"].apply(lambda s: s.abs().median()),
        "median_cross_track_km": g["cross_track_km"].apply(lambda s: s.abs().median()),
    }).round(2)
    out.index = [f"{int(i.left)}-{int(i.right) if i.right < 1e4 else '+'} h" for i in out.index]
    return out.rename_axis("time since element-set epoch")


def plot(df, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["gap_hours"], df["error_km"], s=6, alpha=0.25, color="C0", label="each pair")
    df = df.copy()
    df["bin"] = pd.cut(df["gap_hours"], GAP_EDGES_H, right=False)
    g = df.groupby("bin", observed=True)
    x = g["gap_hours"].median()
    ax.plot(x, g["error_km"].median(), "o-", color="C3", label="median")
    ax.plot(x, g["error_km"].quantile(0.95), "s--", color="C1", label="95th percentile")
    ax.axhline(NET_RADIUS_KM, color="gray", ls=":", label=f"net radius ({NET_RADIUS_KM} km)")
    ax.set(xlabel="Hours since element-set epoch", ylabel="Position error (km)", yscale="log",
           title="SGP4 prediction error vs time since epoch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csvs", nargs="*", default=["space_debris_history_7d.csv"],
                   help="element-set CSV file(s)")
    p.add_argument("--max-gap-days", type=float, default=14)
    p.add_argument("--max-pairs", type=int, default=30000)
    args = p.parse_args()

    sets = load_sets(args.csvs)
    if not sets:
        raise SystemExit("No object has two or more different element-set epochs in these files.")
    rng = np.random.default_rng(RANDOM_SEED)
    df = compute_pairs(sets, args.max_gap_days, args.max_pairs, rng)
    if df.empty:
        raise SystemExit("No usable pairs (check the epoch gaps).")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / "sgp4_error_pairs.csv", index=False)
    summary = summarize(df)
    summary.to_csv(OUTPUT_DIR / "sgp4_error_summary.csv")
    plot(df, OUTPUT_DIR / "sgp4_error_growth.png")
    print(f"\nPairs used: {len(df)} | gaps {df['gap_hours'].min():.1f} to {df['gap_hours'].max():.1f} h\n")
    print(summary.to_string())

    near = df[(df["gap_hours"] >= 18) & (df["gap_hours"] <= 30)]
    if len(near):
        print(f"\nAbout 24 h after epoch: median {near['error_km'].median():.2f} km, "
              f"95th percentile {near['error_km'].quantile(0.95):.2f} km ({len(near)} pairs). "
              f"Net radius is {NET_RADIUS_KM} km.")
    else:
        print("\nNo pairs with a 18-30 h gap, so no 24 h figure. Use --history data for short gaps.")
    print("Saved sgp4_error_pairs.csv, sgp4_error_summary.csv, sgp4_error_growth.png in", OUTPUT_DIR)


if __name__ == "__main__":
    main()