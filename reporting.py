"""CSV files, PNG plots, and the HTML report."""

import base64
import html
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
    EARTH_RADIUS_KM,
    NET_RADIUS_KM,
    N_RELEASES,
    OUTPUT_DIR,
    RELEASE_STEP_HOURS,
    SAVE_TRAJECTORIES,
    START_DELAY_HOURS,
    STEP_SECONDS,
    TRACK_HOURS,
    TRACK_STEP_SECONDS,
    WINDOW_SECONDS,
)
import matplotlib
matplotlib.use("Agg")  # save PNGs without opening windows
import matplotlib.pyplot as plt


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