# Space Debris Destroyers - MCEN 1030 Final Project
Authored by Maddie Christianson, Alexis Nikolich, and Corinne Smith 

A Python model that uses real tracked space debris data to find where a circular net would capture the most debris, when to release it, and which ground launch site could deliver it there. 

# **The Report:**
  *The report includes our results. Results are also viewable on our page here:  https://maddiechr.github.io/MCEN1030-Final-Project/*

# What the project does: 
1. Loads current debris elements from Space-Track (~8,000 objects within 400-1,200km in altitude)
2. Uses SGP4 to predict every objects position over time (24 hours)
3. Tests candidate net placements at multiple release times and counts how many object pass through the net
4. Compares the best placement against a random placement baseline and sweeps the net radius
5. Works which launch sites can reach the net's orbit, when the site's launch window opens, and the rough cost of arriving on time
6. Follows captured objects for 24 hours to see how the cloud spreads
7. Measures how SGP4 prediction error grows with time to show how far predictions can be trusted

# Model Assumptions
* The net is launched from the ground, **not** deployed from a satellite in orbit
* The net is circular and fixed in space
* The score counts objects and there is no weighting by size nor mass
* The net radius an assumed capture radius, not a physical design
* Positions are in the TEME frame

# Limitations
* The net is static, no dynamics, relative speed capture, or capture mechanics
* No ascent flight path. Launch analysis gives site feasibility, launch windows, lead time and a first-order phasing cost **only**.
* Launch inclination limits came form published sources. Sites with no numeric limits or an assumed limit are flagged in the output.
* Object-based candidate placements are centered on real objects so they bias occupied space.
* Net radii at or below ~1km are within SGP4 error and should not be trusted.

# Setup
*Requires Python 3.9 or newer* | Packages: numpy, pandas, matplotlib, sgp4, requests
# Getting the Data
Data comes from Space-Track, a free account is required. 
Account password is not stated in any files, instead it is set as environment variables for your terminal session. 

Powershell: 
```
$env:SPACETRACK_USER = "you@email.com"
$env:SPACETRACK_PASSWORD = "your-password"
```
Then: 
```
python download.py
python download.py -history 7 --count 100
```
Data files are not stored in this repository due to size. Space-Track asks users not to repeat identical pulls more than once per hour. 

The analysis in this repository used the catalog downloaded on 2026-11-18 at 8:43 PM Mountain Standard Time (2026-11-19 03:43 UTC) saved as **live_space_debris.csv**

# Running the Analysis

**First time setup for new user (only once)**

After cloning the GitHub repo and opening it in VS Code run:
```
python -m venv .venv
```
Install required libraries,
```
.\.venv\Scripts\python.exe -m pip install numpy pandas requests sgp4 matplotlib
```
Download the latest debris data --> through the terminal:
```
.\.venv\Scripts\python.exe download.py --update-live
```
*saves as 'live_space_debris.csv' file*

Run simulation (same terminal):
```
.\.venv\Scripts\python.exe run.py
```
The download.py --update-live allows for run.py to recognize the file and finish the simulation.


The first run will take several minutes. It prints a self-test result, one block per release time, the best net, the launch-site table and a recommended launch, then writes the files listed below. 

Retrieving HTML file, run:
```
Get-ChildItem -Recurse -Filter *.html
```
Refresh the code explorer tab and open the docs dropdown
index.html should be inside, right click and hit 'reveal in file explorer' this should open a webpage with results.

To only run the hit self test: 
```
python test_net.py
```
# Settings
All settings are included in *configuration.py*. The ones most likely to be changed are: 
| Setting | Meaning |
| --- | -- |
| FIXED_BASE_TIME | Clock time everything is measured from. Set to 2026-11-19T04 : 00:00+00:00, just after data downloaded. Keep this time matched to the CSV. *None* uses the current time, changing results each run. |
| START_DELAY_HOURS, RELEASE_STEP_HOURS, N_RELEASES | First release time and the spacing and number of release times tested |
| NET_RADIUS_KM | Net radius used for placement search |
|SWEEP_RADII_KM | Radii tested in the radius sweep |
| CANDIDATE_COUNT, BASELINE_COUNT | Number of object-based and random placements tested. **Keep them equal** |
| ALT_MIN_KM, ALT_MAX_KM | Altitude band of debris included |
|TRACK_HOURS | How long captured objects are followed |

# Reproducibility
The same CSV, configuration.py, and FIXED_BASE_TIME give the same results. Every run writes run_settings.json with the settings and input file date it used. Random choices use RANDOM_SEED. 

# Output Files
Written by run.py: 
| File | Contents |
| --- | ---- |
| release_time_summary.csv | Best and median captures at each release time, object-based vs. random | 
| net_candidate_scores.csv | Every candidate net placement and its capture count |
| best_net_captured.csv | The objects captured by the best net |
| radius_sweep.csv | Captures at each tested net radius, for the best and median placements |
| site_release_matrix | Every launch site against every release time: feasibility, window, lead time, cost |
| launch_site_ranking.csv | Launch sites ranked for the best release time |
| cloud_spread_over_time.csv | How far the captured objects spread from the net over 24 hours | 
| tracked_trajectories_long | Positions of captured and sampled objects over 24 hours |
| future_debris_positions.csv | Every object's position and velocity at the start time |
| debris_trajectories.csv | Every object's position at every time step |
| run_settings.json | Settings and input-file date for this run |
| plot_1 to plot_9 | Altitude vs. inclination, search vs. baseline, radius sweep, release time, net view, launch sites, ground tracks, cloud spread, captured altitude |
| results_report.html | All of the above in one page; open it in a browser |

Written by sgp4error.py: 
| File | Contents |
| --- | --- |
| sgp4_error_summary.csv | Median, 95th percentile and maximum error by time since epoch, split into along-track, radial and cross-track |
| sgp4_error_pairs.csv | Every pair compared |
| sgp4_error_growth.png | Error against time with the net radius as a reference line | 
# SGP4 Error Study 
```
python sgp4error.py
space_debris_history_7d.csv
```
For each object with two element sets, the older set is predicted forward to the newer set's epoch and compared with the newer set's position at its own epoch. Result: about 24 hours after an element's set epoch, median position error is 0.20 km and the 95th percentile is 0.98 km. The reference is a newer SGP4 fit, not a direct observation, and the sample is a subset of objects. 

# Files in This Repository
| File | Purpose |
| --- | --- |
| configuration.py | All setting, launch sites and their inclination limits |
| data.py | Loads the CSV and predicts positions with SGP4 |
| launch.py | Launch feasibility, windows, lead time, phasing cost |
| net.py | Net hit test, placement search, radius sweep, self-test | 
| tracking.py | 24-hour tracking of captured objects | 
| reporting.py | CSV files, plots, and the HTML report |
| run.py | Runs the whole analysis |
| download.py | Downloads data from Space-Track | 
| sgp4error.py | SGP4 error-growth study | 

# Data & Credits 
Debris element sets from Space-Track.org (US Space Force). Orbit prediction with the sgp4 Python library. Launch-site inclination limits are drawn from published range and vehicle documents; the limits are listed with their status in configuration.py. 
