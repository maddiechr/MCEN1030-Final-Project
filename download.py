"""Download debris element sets from Space-Track.

Credentials come from environment variables (never type a password into a file):
    Windows PowerShell:   $env:SPACETRACK_USER = "you@email.com"
                          $env:SPACETRACK_PASSWORD = "your-password"
If they are not set, the script asks you in the terminal.

Usage (run from the project folder):
    python src/download.py                       current debris catalog -> <data folder>/space_debris_<UTC time>.csv
    python src/download.py --update-live         same, and also copies it to live_space_debris.csv
    python src/download.py --history 7 --count 100
                                                 last 7 days of element sets for 100 sampled objects, 25 per request
                                                 -> <data folder>/space_debris_history_7d.csv  (for sgp4_error.py)

Space-Track asks users not to pull the same data more than about once an hour.
"""

import argparse
import os
import shutil
import time
from datetime import datetime, timezone
from getpass import getpass

import numpy as np
import pandas as pd
import requests

from configuration import ALT_MAX_KM, ALT_MIN_KM, EARTH_RADIUS_KM, INPUT_FILE, MU, RANDOM_SEED

LOGIN_URL = "https://www.space-track.org/ajaxauth/login"
QUERY = "https://www.space-track.org/basicspacedata/query/"
DATA_DIR = INPUT_FILE.parent          # downloads go next to live_space_debris.csv

# login prompt asking user for username (email) and password
def login():
    """Log in once and return the session."""
    user = os.getenv("SPACETRACK_USER") or input("Space-Track email: ")
    password = os.getenv("SPACETRACK_PASSWORD") or getpass("Space-Track password: ")
    session = requests.Session()
    response = session.post(LOGIN_URL, data={"identity": user, "password": password}, timeout=30)
    response.raise_for_status()
    return session

# downloads csv file of space debris from space track
def fetch_csv(session, url):
    """Download one CSV and check that it looks right."""
    response = session.get(url, timeout=300)
    response.raise_for_status()
    first_line = response.text.splitlines()[0] if response.text else ""
    if "NORAD_CAT_ID" not in first_line:
        raise ValueError("Response is not the expected CSV. First 200 characters: " + response.text[:200])
    return response.text


def sample_ids(count):
    """Pick object IDs inside the altitude band from the CSV you already have."""
    df = pd.read_csv(INPUT_FILE)
    n = df["MEAN_MOTION"].astype(float) * 2 * np.pi / 86400
    alt = (MU / n**2) ** (1 / 3) - EARTH_RADIUS_KM
    ids = df.loc[(alt > ALT_MIN_KM) & (alt < ALT_MAX_KM), "NORAD_CAT_ID"].astype(int).to_numpy()
    rng = np.random.default_rng(RANDOM_SEED)
    return sorted(rng.choice(ids, size=min(count, len(ids)), replace=False).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--update-live", action="store_true",
                   help="also copy the download over live_space_debris.csv (keep a backup first)")
    p.add_argument("--history", type=int, metavar="DAYS", help="download past element sets instead")
    p.add_argument("--count", type=int, default=100, help="objects to sample for --history")
    p.add_argument("--chunk", type=int, default=25, help="objects per request for --history")
    args = p.parse_args()
    DATA_DIR.mkdir(exist_ok=True)

    session = login()

    if args.history:
        ids = sample_ids(args.count)
        chunks = [ids[i:i + args.chunk] for i in range(0, len(ids), args.chunk)]
        pieces, header, failed = [], None, 0
        for n, chunk in enumerate(chunks, start=1):
            url = (QUERY + f"class/gp_history/NORAD_CAT_ID/{','.join(map(str, chunk))}/EPOCH/%3Enow-{args.history}"
                   "/format/csv")
            try:
                lines = fetch_csv(session, url).splitlines()
            except (requests.HTTPError, ValueError) as exc:
                failed += 1
                print(f"  request {n}/{len(chunks)} failed: {str(exc)[:150]}")
                continue
            header = header or lines[0]
            pieces.extend(lines[1:])
            print(f"  request {n}/{len(chunks)} ok: {len(lines) - 1} element sets")
            time.sleep(3)                      # stay well under Space-Track's rate limit
        if not pieces:
            raise SystemExit("Every request failed. Try --count 25 --chunk 5, or wait an hour and retry.")
        out = DATA_DIR / f"space_debris_history_{args.history}d.csv"
        out.write_text(header + "\n" + "\n".join(pieces) + "\n", encoding="utf-8")
        print(f"Saved {out} ({len(pieces)} element sets; {failed} of {len(chunks)} requests failed)")
        return

    url = QUERY + "class/gp/OBJECT_TYPE/DEBRIS/DECAY_DATE/null-val/format/csv"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%MZ")
    out = DATA_DIR / f"space_debris_{stamp}.csv"
    out.write_text(fetch_csv(session, url), encoding="utf-8")
    print("Saved", out, "(download time", datetime.now(timezone.utc).isoformat(timespec="minutes"), "UTC)")
    if args.update_live:
        shutil.copyfile(out, INPUT_FILE)
        print("Copied to", INPUT_FILE)


if __name__ == "__main__":
    main()
