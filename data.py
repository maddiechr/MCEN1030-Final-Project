"""Load the Space-Track CSV and predict positions with SGP4."""

from collections import Counter
import numpy as np
import pandas as pd
from sgp4 import omm
from sgp4.api import Satrec
from sgp4.api import SatrecArray
from sgp4.api import jday
from configuration import (
    ALT_MAX_KM,
    ALT_MIN_KM,
    EARTH_RADIUS_KM,
    MU,
)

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
