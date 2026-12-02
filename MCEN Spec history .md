## **Specification history**

### **Nov 10, 2026 — Kickoff and First Specifications**

* **Core Goal:** Use space-debris data to find the densest debris "cloud", then work out the best place to launch a net to capture debris.  
* **Data Sources:** Space-Track as the main continuous source, Celes-Trak was an original backup but we decided to only use Space-Track going forward  
* **Change:** After instructor feedback from our proposal, the goal gained three parts: altitude handling, trajectory prediction, and a search for the best release moment.  
* **Change:** Specs and prompt steps were rewritten from scratch to include that feedback and the earlier chats.  
* **Key Assumptions:** Δv is the cost of getting the net to the target orbit. The altitude band and the search horizon are fixed parameters. The net is circular, so it adds one parameter, a radius.  
* **Also Worked Through:** Propagating the debris population forward in time, a density method based on orbital elements (altitude, inclination, node angle), and a validation test. The density method was discussed but not coded. Scoring and launch sites were not yet fully worked through  
* **Initial Prompt / Approach:** “How might we calculate the densest ‘cloud’ of space debris from data before finding the best location to launch a net to catch debris”

### **Nov 12, 2026 — Pin-Up \#1 & First Code** 

* **Change:** Addressed feedback by keeping each capture window short and treating long-range prediction separately.  
* **Reason:** SGP4 error grows with time since each element set's epoch, mostly along the orbit, so a long sweep is less accurate than a short one.  
  * Knowing this, we still have a search horizon of \~24 hours because realistically there is only so short a time we can go when thinking about logistics of then launching the net.   
* **Change:** Started the code. A notebook logs in to Space-Track and downloads current debris data (object type debris, no decay date) to `live_space_debris.csv`.  
* **Next Steps Set:** Plot altitude against inclination, then propagate a few objects with SGP4.  
* **Change:** Space-Track credentials moved out of the notebook into environment variables, after a password was pasted into the code.  
* **Key Prompt Used:** “We need a starting point for finding the ‘densest’ area of debris and using SGP4.”

**Nov 17, 2026 — Array Propagation and Outputs**

* **Change:** Fixed the notebook's `continue`\-statement error and replaced the per-object loop with array propagation (all objects and times in one SGP4 call).  
* **Change:** Added the altitude filter (400–1200 km), checked on mean altitude at load time and again on predicted altitude at the start time. Coming from researched definitions of LEO and feedback from pin-up 1\.   
* **Change:** Restored the CSV outputs after noticing the array version had dropped the object names and files. Results: a snapshot of 8,191 objects with 16 columns and 991,111 trajectory rows.  
* **Result:** A radius test on one candidate gave 1 crossing at 1, 5, 20 and 50 km. Over the sampled candidates, the best net crossed 45 objects (mean 2.41, median 2.0).  
* **Next Steps Set:** Add a random baseline and a radius sweep, to see whether the best net beats chance.  
* **Key Prompt Used:**

### **Nov 18, 2026 — Minimum Viable Script**

* **Change:** Combined group members’ code in one VS Code script that wrote `debris_trajectories.csv`, `future_debris_positions.csv` and `net_candidate_scores.csv`.  
* **Change:** Rewrote it as a minimum viable version (about 547 lines): random baseline, radius sweep (0.1–100 km), release-time search, launch-site ranking by Δv across 11 sites, candidate summary CSVs, basic plots and a self-test with 5 synthetic cases.  
* **Key Assumptions:** 50 km net radius, 300 candidates and 300 baseline placements, 5 s steps over a 600 s window, altitude band 400–1200 km. All were working values, not justified choices.  
* **Change:** Wanted object positions predicted at least 24 hours ahead, even at lower SGP4 accuracy, and chose continuous tracking of the captured objects over just later release times.  
* **Decision:** Split the single script into several files for GitHub later.  
* **Clarified:** What the radius-sweep CSV and the best-net CSV are for, and which output files the rest of the program actually uses.  
* **Key Prompt Used:**

### **Nov 29, 2026 — Real Run, Design Decisions, Launch Rebuild, SGP4 Study, and Repository Push** 

* **Result:** Updated run on real Space-Track data. The best 50 km net, centered on a Fengyun-1C fragment at about 835 km and 98.7 degrees, captured 48 other objects against a random maximum of 5 (median 0). The best release time was the last of the 6 tested, about 11 hours out.  
* **Change:** Added a self-contained HTML report (summary cards, tables, embedded plots) and the 24-hour tracking section. Explained the self-test, the tracking section and the closing "Model limits" line.  
* **Audit:** Listed what was not ready for submission: release horizon at the edge of the range, no SGP4 error-growth measurement, unjustified net radius and candidate count, no validation beyond the self-test, and no repository structure.  
* **Decision:** The net is launched from the ground; it is circular; it is fixed in space during the window; the score counts objects with no weighting.  
* **Change:** Rebuilt the launch analysis. The Δv-only ranking is replaced by direct-launch feasibility from published inclination limits, a launch window 1–24 hours before release, lead time, and a first-order phasing cost. The script now outputs a recommended launch. On test data it recommended a southern-hemisphere site.  
* **Reason:** In the real run all 11 sites reached the inclination directly and Δv differed by only a few m/s, so the launch bar chart looked flat. Peer reviewers noticed and was visible in the plots.  
* **Change:** added a base time to the code so that every run does not pull new data from Space-Track, allowing for the run to be repeatable.   
* **Key Assumptions:** 600 s ascent time, 15 degree ascent arc, 1 degree tolerance on published limits. Sriharikota's upper limit is an assumption, and three sites have no numeric limits found.  
* **Planned:** Split into modules (config, data, net, launch, tracking, reporting, run), set a fixed UTC base time with the input CSV archived beside it, and lengthen the release horizon (for example 9 releases 3 hours apart).  
* **Peer Feedback:** Worked through plans from peer feedback from pin up 2  
* **Change:** Pushed all code to GitHub after splitting into modules. AI helped in troubleshooting issues with pushing files etc.   
* **Change:** Added a new file, [sgp4error.py](http://sgp4error.py), to examine error growth in SGP4 as time passes.   
* **Result:** SGP4 error study on element-set pairs. About 24 hours after the set’s epoch, the median position error is \~0.2km against a 50km net radius.   
* **Planned:** We need to lengthen the time horizon after release, re-run everything with a fixed base time, write the README and re-push changes and new files.   
* **Review:** Judges if code could be submitted as-is. Found a need to re-record some numbers after fixing the base time and filling placeholders. 


### **Code was finalized on November 30,2026 in-class**

### **Final Set Parameters**

| Parameter | Setting |
| :---- | :---- |
| Altitude Band | 400-1200km |
| Net radius | 50km |
| Candidate net placements | 1000 |
| Random baseline count  | 1000 |
| Release times  | 13, every 2 hr, first at \+1 hr (\~25 hrs) |
| Capture window | 600s at 5s steps  |
| Tracking | 24hr at 60s steps, 100 sampled objects |
| Launch lead time  | 1-24hr before release  |
| Ascent time and arc | 600s and 15 degrees  |
| Base time | 2026-11-19T04:00:00+00:00 |

