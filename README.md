# hotspots-policing-simulation

A desktop app that runs two models of robbery and hot spots policing in
**Chicago Police District 11 (Harrison)**:

1. an **agent-based model (ABM)** that follows the rules of Weisburd, Braga,
   Groff and Wooditch (2017), and
2. a **system dynamics (SD) model**, the expected-value form of the same rules,
   solved with Euler or RK2.

Every model constant that can vary is an input in the app. The study-design
constants (area, grid, crime type, population) are fixed and shown read-only.
The crime is **all robberies** (Primary Type = ROBBERY, every location).

## Run it

```
pip install -r requirements.txt
python app.py
```

You need Python 3.9 or newer; `tkinter` comes with the python.org installer on
Windows. The first run reads `data/Chicago_crimes_*.csv` once and keeps the
robberies in `data/cache/robberies_all_chicago.csv`.

### How the app is laid out

* **Header:** the **Patrol scenario** selector (No police, Random patrol, Low or High intensity at hot spots, or Custom), then Run ABM, Run SD, Run both and Stop. Choosing a scenario sets the police inputs, so the next run uses it; run labels start with the scenario. The menus hold File (save, load, reset
  inputs, export results), Run, Experiments and Help.
* **Left, Model inputs:** tabs for inputs used by both models, ABM only, SD only, and the
  fixed constants. Hover over an input name or its ⓘ for its meaning, default and source.
  Changed inputs turn blue.
* **Right, tabs:**

| Tab | What it shows |
|---|---|
| ABM live | **Run ABM plays here.** Run 1 is shown on a fixed map of District 11 (OpenStreetMap streets, rail and parks, the 15 beats, the 20 hot spot cells) with the agents moving on it, like a NetLogo world. Green dots are citizens out, orange dots waiting offenders, red dots motivated offenders, blue squares random-patrol officers, purple triangles officers at hot spots; light blue cells are within 329 ft of an officer. A robbery shows as a large yellow star with a red line from the offender, a red banner on the map and a row in the robbery feed (time, beat, chronic or other offender, people in the cell). After 24 hours its mark turns into a small dark star that **stays for the whole run**. Pause, Step 1 hour and the Speed slider (Slow to Fastest) control the playback. If Runs per setting is above 1, the other runs then go in the background and the average is logged. |
| SD live | **Run SD draws here** as the model is solved: robberies so far against observed, robberies per day, the offender stocks (waiting, motivated), and offenders removed after arrest with the fear index. Animation sets how long the replay takes (slow, normal, off). |
| Results | The 4 graphs of the selected runs: robberies per day (7-day mean) against observed; robberies by zone (hot spots, 330 ft and 660 ft buffers, rest of the district); motivated offenders (left axis) and offenders removed after arrest (right axis); fear index and patrol officers. |
| Maps | Robberies per cell, observed and simulated |
| Runs | Every finished run (from Run ABM, Run SD and the experiments). Select runs to compare them and list the inputs that differ |
| Experiments | Calibration of the threshold (with SD or ABM, with a plot of the search), the Weisburd conditions, parameter sweeps and the SD step-size study, each with its own Run button |
| Log | Messages from every run |

Shortcuts: F5 Run ABM, F6 Run SD, Esc Stop, Ctrl+S save inputs, Ctrl+O load inputs, Ctrl+E export.

## Fixed constants

| | |
|---|---|
| Area | Chicago Police District 11 (Harrison), 15 beats |
| Grid | 250 ft (76.2 m) cells, 2,730 cells inside the district |
| Coordinates | dataset X/Y, Illinois State Plane East (EPSG:3435), feet |
| Crime | all robberies (Primary Type = ROBBERY), every location |
| Calibration year | 2024 (riskiness, hot spots, seasonality, target count) |
| Citizens | 70,474 (2020 Census) |
| Offenders | 6,519 = 9.25% of citizens |
| Chronic offenders | 326 = 5% of offenders, motivation 10 |
| Other offenders | 6,193, motivation uniform 6 to 9 |
| Non-offenders | 63,955, motivation 0 |
| Riskiness of location | 2024 robberies in the cell, capped at 6 |

## The rules both models share

* **Citizens.** In every tick, each citizen is out in public with the watch's
  probability (× monthly seasonality from 2024 data, × (1 − fear effect × fear)).
  A citizen who is out is at one of their activity cells. Cells are weighted by
  1 + pull × riskiness. In the ABM each citizen has a home cell and 4 activity
  cells and makes outings: an outing lasts 2 hours on average and a stay at one
  place 1 hour, after which the citizen walks to another of their places. The
  chance of leaving home is set so that the share out at any moment equals the
  watch's share, so the SD model, which only needs that share, is unchanged.
* **Decision.** Once per tick, each motivated offender who is out goes through
  Weisburd's three steps:
  1. Is there another citizen in the cell?
  2. Is an officer within 329 ft?
  3. Is V = Attractiveness − (PG + (NA − 2) + PC) + Motivation + Riskiness ≥ threshold?

  Here A and PG ~ N(5.5, 1.2) within 1 to 10, NA = citizens in the cell,
  PC ~ U(−5, 5), and motivation is 10 for chronic offenders and U(6, 9) for the
  others. Riskiness is the 2024 count in the cell, capped at 6.
* **Waiting.** After a robbery, and at the start, other offenders wait U(0, 30)
  days. Chronic offenders do not wait. The SD model uses an exponential wait with
  the same 15-day mean.
* **Arrest.** This is our addition and is not in Weisburd: the 2024 District 11
  robbery arrest share is 4.2%, and an arrested offender is removed for 60 days on average.
* **Police.** Present-for-duty officers per watch and month from the staffing
  file, × patrol share. Random patrol officers stand in random cells of their
  beat. Hot spot officers spend their time share at distinct hot spots.
* **Feedback loops**, off by default: fear (R1) and offender turnover with
  recruitment (R2).

### SD equations

For other (g = 0) and chronic (g = 1) offenders, with C_g = M_g · r_g(t):

```
dU_g/dt = -U_g/W_g + C_g (1 - p_arrest) + J_g/T_jail - U_g/T_career + recruit_g
dM_g/dt =  U_g/W_g - C_g - M_g/T_career          (W_g = 0: U_g stays 0, flows go to M_g)
dJ_g/dt =  C_g p_arrest - J_g/T_jail
dF/dt   = (C/(C + C_half) - F)/T_fear
r_g(t)  = Σ_watch 8 h × (decisions per hour) × Σ_cells P(out) π_c P(no officer near c)
          × Σ_k Poisson(k; λ_c) P(A - PG - PC + M_g >= threshold - R_c + k - 1)
```

## Results with the default inputs (2024, one year)

Threshold 17.77 (SD calibrated). ABM figures are the mean of 2 runs.

| | ABM | SD | Observed |
|---|---|---|---|
| Robberies on the grid | 547 | 631 | 633 |
| In the 20 hot spots | 51 | 81 | 95 |
| Share by chronic offenders (5% of offenders) | 52% | | Weisburd: ~50% |
| Share by the top 5% of offenders | 82% | | |
| Share on repeat victims | 31% | | |
| 2025 test year (same threshold) | 532 | 628 | 435 |

The ABM reproduces the observed 633 at threshold 17.65 (636); at that threshold
the SD model gives 747. Use **Calibrate with ABM** to fit the ABM exactly.

Weisburd conditions, % change against random patrol (ABM with 2 runs):

| | ABM district | ABM hot spots | SD district | SD hot spots | Weisburd district | Weisburd hot spots |
|---|---|---|---|---|---|---|
| No police | +11.6 | +2.9 | +7.4 | +6.1 | | |
| Low intensity | −2.0 | −25.5 | −3.2 | −26.4 | −2.4 | −18.8 |
| High intensity | −10.1 | −82.4 | −9.5 | −80.9 | −11.7 | −77.3 |

The ABM gives about 13% fewer robberies than the SD model with the same
threshold. In the ABM, each offender keeps the same 4 places, so an offender whose
places are all low-risk rarely robs. The SD model spreads every offender over
all cells. The score is a threshold rule, so this difference in exposure
changes the total. This is the cost of aggregation.

The 2025 test overpredicts in both models: observed robbery fell 31% in
District 11 from 2024 to 2025 while staffing rose, so something outside the
model (fewer offenders, other policing) changed.

## Assumptions to check

* 40 of the 673 District 11 robberies of 2024 fall in edge cells whose centre
  is outside the boundary or have no coordinates. That is why the target is 633.
* The 2025 crime file ends on 27 Dec 2025.
* Our 250 ft cells are much larger than Weisburd's 47 ft cells, and everyone
  in a cell counts toward guardianship (NA). The threshold therefore had to come
  down from 20 to 17.77 to give the observed count.
* The shares of citizens out in public per watch are not measured. Sweep them.

## Files

```
app.py              GUI (tkinter + matplotlib), including the live ABM view
hps/params.py       fixed constants and every input (default, unit, meaning, model)
hps/data.py         loading data, coordinates, grid, beats, staffing, map layers
data/streets_osm.json  OpenStreetMap streets, rail and parks for the live view background
hps/world.py        the shared world and the expected-value rules
hps/abm.py          agent-based model (step by step, used by the live view)
hps/sd.py           system dynamics model
hps/experiments.py  calibration, Weisburd conditions, sweeps
hps/metrics.py      outputs computed the same way for both models
```

## All inputs

| Input | Key | Default | Unit | Used by | Meaning |
|---|---|---|---|---|---|
| Simulated year | `sim_year` | 2024 |  | both | 2024 = calibration year, 2025 = test year. Sets staffing, seasonality and the observed robberies used for comparison. Riskiness and hot spots always come from 2024. |
| Simulated days | `sim_days` | 365 | days | both | Days simulated from 1 January of the simulated year. |
| Burn-in days | `burn_in_days` | 30 | days | both | Days simulated before 1 January and not counted, so offenders' waiting times settle. |
| Decision interval (tick length) | `tick_minutes` | 60 | minutes | both | Every tick citizens' positions are redrawn and each motivated offender who is out assesses one opportunity (Weisburd: every minute while travelling). Both models use it: the SD rate is the chance per decision / tick length. 60 keeps an ABM year to about a minute. |
| Random seed | `seed` | 1 |  | both | Seed for the random numbers (ABM runs use seed, seed+1, ...). |
| Share of citizens in public, day watch | `out_day` | 0.1 |  | both | Probability that a citizen is out in public space during a day-watch hour (7 am to 3 pm). Only citizens out can rob or be robbed. |
| Share of citizens in public, evening watch | `out_evening` | 0.1 |  | both | Same for the evening watch (3 pm to 11 pm). |
| Share of citizens in public, early-morning watch | `out_night` | 0.04 |  | both | Same for the early-morning watch (11 pm to 7 am). |
| Pull of risky places | `place_attraction` | 2.0 |  | both | Where citizens go: cell weight = 1 + this x riskiness (0 to 6). 0 spreads people evenly. |
| Monthly seasonality from data | `seasonality` | True |  | both | Multiply the share in public by the month's 2024 robbery count / mean month. |
| Victimisation score threshold | `threshold` | 17.77 |  | both | Robbery when Attractiveness - Guardianship + Motivation + Riskiness >= this (Weisburd et al. 2017: 20, chosen to give realistic robbery rates). The default 17.77 reproduces the 633 observed 2024 robberies on the grid in the SD model (the ABM matches at 17.65); use Calibrate to refit. |
| Attractiveness mean | `attract_mean` | 5.5 |  | both | Each citizen's attractiveness ~ Normal(mean, SD), kept within 1 to 10. |
| Attractiveness SD | `attract_sd` | 1.2 |  | both |  |
| Self-guardianship (PG) mean | `guard_mean` | 5.5 |  | both | Each citizen's self-guardianship ~ Normal(mean, SD), kept within 1 to 10. |
| Self-guardianship (PG) SD | `guard_sd` | 1.2 |  | both |  |
| Perceived capability range (PC) | `pc_range` | 5.0 |  | both | Guardianship G = PG + (citizens in the cell - 2) + PC, PC ~ Uniform(-range, +range), drawn at each decision. |
| Motivation, chronic offenders | `chronic_motivation` | 10.0 |  | both |  |
| Motivation, other offenders: minimum | `motivation_min` | 6.0 |  | both | Other offenders' motivation ~ Uniform(min, max). |
| Motivation, other offenders: maximum | `motivation_max` | 9.0 |  | both |  |
| Riskiness of location from data | `use_data_risk` | True |  | both | On: riskiness = 2024 robberies in the cell, capped at 6. Off: riskiness 0 everywhere (simplified level). |
| Waiting time, other offenders: maximum | `max_wait_days` | 30.0 | days | both | After a robbery (and at the start) other offenders wait Uniform(0, max) days before offending again (Weisburd: 0 to 30 days). The SD model uses an exponential wait with the same mean. |
| Waiting time, chronic offenders | `chronic_wait_days` | 0.0 | days | both | Weisburd: 0 (chronic offenders act on every opportunity). |
| Arrest probability per robbery | `p_arrest` | 0.042 |  | both | Not in Weisburd. District 11 robbery arrest share: 2024 4.2%, 2025 6.5%. 0 switches arrests off. |
| Mean time removed after arrest | `jail_days` | 60.0 | days | both |  |
| Officers on duty | `staffing` | monthly from data |  | both | Present-for-duty officers of each watch from cpd_staffing_by_district_month_2024_2025.csv. |
| Fixed officers per watch | `fixed_officers` | 60 | officers | both | Used only when 'Officers on duty' = fixed number. |
| Share of on-duty officers on patrol | `patrol_share` | 0.7 |  | both | Present-for-duty counts include supervisors and desk staff; this share patrols. |
| Deterrence radius | `deterrence_ft` | 329.0 | ft | both | No robbery in a cell whose centre is within this distance of an officer (Weisburd et al. 2017: 7 cells = 329 ft). |
| Number of hot spot cells | `n_hotspots` | 20 | cells | both | Top cells by 2024 robbery count (Weisburd et al. used 20 hot spots). |
| Share of patrol officers assigned to hot spots | `hs_officer_share` | 0.0 |  | both | 0 = random patrol. Weisburd low intensity = 1/3, high = 1/2. |
| Share of their time at hot spots | `hs_time_share` | 1.0 |  | both | Weisburd low intensity = 0.5, high = 1. The rest of the time they patrol at random. |
| Re-select hot spots every | `hs_refresh_days` | 0 | days | both | 0 = fixed hot spots. Otherwise the top cells of the last period's simulated robberies become the new hot spots (Dallas used 60 days). |
| Inner buffer | `buffer1_ft` | 330.0 | ft | both | Cells within this distance of a hot spot form the inner displacement buffer. |
| Outer buffer | `buffer2_ft` | 660.0 | ft | both |  |
| Fear effect on going out | `fear_effect` | 0.0 |  | both | Loop R1. Share in public is multiplied by (1 - this x fear). 0 switches it off. |
| Robberies per day for half fear | `fear_half_rate` | 2.0 | per day | both | Fear target = C / (C + this), C = robberies per day. |
| Fear adjustment time | `fear_delay_days` | 30.0 | days | both |  |
| Mean offending career | `desist_days` | 0.0 | days | both | Loop R2. Offenders leave at 1/this per day and new ones join so that the pool stays level at the observed robbery rate. 0 switches turnover off. |
| Effect of robbery on recruitment | `success_effect` | 0.0 |  | both | Recruitment x (1 + this x (C / observed C - 1)). Needs turnover on. |
| Activity places per citizen | `activity_nodes` | 4 |  | ABM | Each citizen gets this many places (Weisburd: 4 plus home), drawn by the place weights; when out they are at one of them. |
| Mean time out per outing | `outing_hours` | 2.0 | hours | ABM | Citizens leave home and come back: each outing lasts this long on average. The share out at any time still equals the watch's share, so the SD model is unchanged. |
| Mean time at one place | `dwell_hours` | 1.0 | hours | ABM | While out, a citizen stays at an activity place this long on average, then walks to another of their places (Weisburd: 15 min + U(0, 8 h) at activity places). |
| Runs per setting | `replications` | 3 |  | ABM | Monte Carlo runs with different seeds; results are averaged. |
| Time step | `dt_days` | 1.0 | days | SD | Integration step. The three watches are averaged within a day. |
| Integration method | `method` | RK2 |  | SD | RK2 = Heun's method (improved Euler). |
