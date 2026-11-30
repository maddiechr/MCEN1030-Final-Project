"""Run the whole analysis:  python src/run.py"""

import json
from datetime import datetime
from datetime import timedelta
from datetime import timezone
import numpy as np
import pandas as pd
from configuration import (
    ALT_MAX_KM,
    ALT_MIN_KM,
    BASELINE_COUNT,
    CANDIDATE_COUNT,
    FIXED_BASE_TIME,
    INPUT_FILE,
    NET_RADIUS_KM,
    N_RELEASES,
    OUTPUT_DIR,
    RANDOM_SEED,
    RELEASE_STEP_HOURS,
    START_DELAY_HOURS,
    STEP_SECONDS,
    SWEEP_RADII_KM,
    TRACK_ALL,
    TRACK_HOURS,
    TRACK_SAMPLE_COUNT,
    TRACK_STEP_SECONDS,
    WINDOW_SECONDS,
)
from data import (
    load_debris,
)
from launch import (
    build_site_release_matrix,
    plane_from_state,
    recommend_launch,
)
from net import (
    evaluate_release,
    hits,
    radius_sweep,
    run_self_tests,
)
from tracking import (
    run_tracking,
)
from reporting import (
    make_plots,
    make_report,
    save_state_csvs,
)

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