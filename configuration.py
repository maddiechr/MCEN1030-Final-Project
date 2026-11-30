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

from pathlib import Path


# =============================================================================
# 1. SETTINGS 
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
FIXED_BASE_TIME = "2026-11-19T04:00:00+00:00"         # e.g. "2026-11-18T12:00:00+00:00" for reproducible runs
START_DELAY_HOURS = 1          # first release time = base time + this
RELEASE_STEP_HOURS = 3         # spacing between candidate release times
N_RELEASES = 9                # how many release times to test
WINDOW_SECONDS = 600           # net deployment window, seconds
STEP_SECONDS = 5               # time between predicted positions

# Net and search settings
NET_RADIUS_KM = 25             # development radius; real nets are far smaller (see sweep)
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
