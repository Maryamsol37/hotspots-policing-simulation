"""Constants and inputs of the two models.

FIXED holds the constants of the study design (always District 11, the 250 ft
grid, all robberies, 2024 calibration, the 2020 Census population and the
Weisburd et al. 2017 offender shares). They are shown in the app but are not
inputs.

PARAMS holds the model constants you may want to vary. The GUI builds its
input panel from PARAMS. `scope` says which model uses each one:
    shared - both models read it (this keeps them comparable)
    abm    - only the agent-based model
    sd     - only the system dynamics model
"""
from dataclasses import dataclass, field
import json

# ------------------------------------------------------------------ fixed constants
FIXED = {
    "district": 11,
    "cell_size_ft": 250.0,                 # 76.2 m grid
    "crime_scope": "all robbery",
    "street_locations": ("STREET, SIDEWALK, ALLEY, PARKING LOT / GARAGE (NON RESIDENTIAL), "
                         "PARKING LOT, VACANT LOT / LAND, VACANT LOT"),
    "calib_year": 2024,                    # riskiness, hot spots, seasonality, calibration
    "population": 70474,                   # 2020 Census, District 11
    "n_offenders": 6519,                   # 9.25% x 70,474
    "n_chronic": 326,                      # 5% of offenders, motivation 10
    "max_riskiness": 6,                    # Weisburd et al. 2017: 0 to 6
}
FIXED_LABELS = [
    ("Area", "Chicago Police District 11 (Harrison), 15 beats"),
    ("Grid", "250 ft (76.2 m) cells, 2,730 cells inside the district"),
    ("Coordinates", "dataset X/Y, Illinois State Plane East (EPSG:3435), feet"),
    ("Crime", "all robberies (Primary Type = ROBBERY), every location"),
    ("Calibration year", "2024 (riskiness, hot spots, seasonality, target count)"),
    ("Citizens", "70,474 (2020 Census)"),
    ("Offenders", "6,519 = 9.25% of citizens"),
    ("Chronic offenders", "326 = 5% of offenders, motivation 10"),
    ("Other offenders", "6,193, motivation uniform 6 to 9"),
    ("Non-offenders", "63,955, motivation 0"),
    ("Riskiness of location", "2024 robberies in the cell, capped at 6"),
]


@dataclass
class Param:
    key: str
    label: str
    default: object
    kind: str            # float, int, bool, choice
    group: str
    scope: str = "shared"
    unit: str = ""
    help: str = ""
    choices: tuple = field(default_factory=tuple)
    min: float = None
    max: float = None


P = Param
PARAMS = [
    # ---------------- simulation ----------------
    P("sim_year", "Simulated year", 2024, "choice", "Simulation", choices=(2024, 2025),
      help="2024 = calibration year, 2025 = test year. Sets staffing, seasonality and the "
           "observed robberies used for comparison. Riskiness and hot spots always come from 2024."),
    P("sim_days", "Simulated days", 365, "int", "Simulation", unit="days", min=1, max=3650,
      help="Days simulated from 1 January of the simulated year."),
    P("burn_in_days", "Burn-in days", 30, "int", "Simulation", unit="days", min=0, max=365,
      help="Days simulated before 1 January and not counted, so offenders' waiting times settle."),
    P("tick_minutes", "Decision interval (tick length)", 60, "choice", "Simulation",
      unit="minutes", choices=(15, 30, 60, 120),
      help="Every tick citizens' positions are redrawn and each motivated offender who is out "
           "assesses one opportunity (Weisburd: every minute while travelling). Both models use "
           "it: the SD rate is the chance per decision / tick length. 60 keeps an ABM year to "
           "about a minute."),
    P("seed", "Random seed", 1, "int", "Simulation",
      help="Seed for the random numbers (ABM runs use seed, seed+1, ...)."),

    # ---------------- citizens ----------------
    P("out_day", "Share of citizens in public, day watch", 0.10, "float", "Citizens' routine",
      help="Probability that a citizen is out in public space during a day-watch hour "
           "(7 am to 3 pm). Only citizens out can rob or be robbed.", min=0, max=1),
    P("out_evening", "Share of citizens in public, evening watch", 0.10, "float", "Citizens' routine",
      help="Same for the evening watch (3 pm to 11 pm).", min=0, max=1),
    P("out_night", "Share of citizens in public, early-morning watch", 0.04, "float",
      "Citizens' routine", help="Same for the early-morning watch (11 pm to 7 am).", min=0, max=1),
    P("place_attraction", "Pull of risky places", 2.0, "float", "Citizens' routine",
      help="Where citizens go: cell weight = 1 + this x riskiness (0 to 6). 0 spreads people evenly.",
      min=0),
    P("seasonality", "Monthly seasonality from data", True, "bool", "Citizens' routine",
      help="Multiply the share in public by the month's 2024 robbery count / mean month."),

    # ---------------- victimisation score ----------------
    P("threshold", "Victimisation score threshold", 17.77, "float", "Victimisation score",
      help="Robbery when Attractiveness - Guardianship + Motivation + Riskiness >= this "
           "(Weisburd et al. 2017: 20, chosen to give realistic robbery rates). The default 17.77 "
           "reproduces the 633 observed 2024 robberies on the grid in the SD model (the ABM matches at "
           "17.65); use Calibrate to refit."),
    P("attract_mean", "Attractiveness mean", 5.5, "float", "Victimisation score",
      help="Each citizen's attractiveness ~ Normal(mean, SD), kept within 1 to 10."),
    P("attract_sd", "Attractiveness SD", 1.2, "float", "Victimisation score", min=0),
    P("guard_mean", "Self-guardianship (PG) mean", 5.5, "float", "Victimisation score",
      help="Each citizen's self-guardianship ~ Normal(mean, SD), kept within 1 to 10."),
    P("guard_sd", "Self-guardianship (PG) SD", 1.2, "float", "Victimisation score", min=0),
    P("pc_range", "Perceived capability range (PC)", 5.0, "float", "Victimisation score",
      help="Guardianship G = PG + (citizens in the cell - 2) + PC, PC ~ Uniform(-range, +range), "
           "drawn at each decision.", min=0),
    P("chronic_motivation", "Motivation, chronic offenders", 10.0, "float", "Victimisation score"),
    P("motivation_min", "Motivation, other offenders: minimum", 6.0, "float", "Victimisation score",
      help="Other offenders' motivation ~ Uniform(min, max)."),
    P("motivation_max", "Motivation, other offenders: maximum", 9.0, "float", "Victimisation score"),
    P("use_data_risk", "Riskiness of location from data", True, "bool", "Victimisation score",
      help="On: riskiness = 2024 robberies in the cell, capped at 6. "
           "Off: riskiness 0 everywhere (simplified level)."),

    # ---------------- offenders ----------------
    P("max_wait_days", "Waiting time, other offenders: maximum", 30.0, "float", "Offenders",
      unit="days", help="After a robbery (and at the start) other offenders wait Uniform(0, max) "
                        "days before offending again (Weisburd: 0 to 30 days). The SD model uses an "
                        "exponential wait with the same mean.", min=0),
    P("chronic_wait_days", "Waiting time, chronic offenders", 0.0, "float", "Offenders", unit="days",
      help="Weisburd: 0 (chronic offenders act on every opportunity).", min=0),
    P("p_arrest", "Arrest probability per robbery", 0.042, "float", "Offenders",
      help="Not in Weisburd. District 11 robbery arrest share: 2024 4.2%, 2025 6.5%. "
           "0 switches arrests off.", min=0, max=1),
    P("jail_days", "Mean time removed after arrest", 60.0, "float", "Offenders", unit="days",
      min=0.01),

    # ---------------- police ----------------
    P("staffing", "Officers on duty", "monthly from data", "choice", "Police",
      choices=("monthly from data", "yearly average", "fixed number"),
      help="Present-for-duty officers of each watch from cpd_staffing_by_district_month_2024_2025.csv."),
    P("fixed_officers", "Fixed officers per watch", 60, "int", "Police", unit="officers",
      help="Used only when 'Officers on duty' = fixed number.", min=0),
    P("patrol_share", "Share of on-duty officers on patrol", 0.7, "float", "Police",
      help="Present-for-duty counts include supervisors and desk staff; this share patrols.",
      min=0, max=1),
    P("deterrence_ft", "Deterrence radius", 329.0, "float", "Police", unit="ft",
      help="No robbery in a cell whose centre is within this distance of an officer "
           "(Weisburd et al. 2017: 7 cells = 329 ft).", min=0),

    # ---------------- policy ----------------
    P("n_hotspots", "Number of hot spot cells", 20, "int", "Hot spots policy", unit="cells",
      help="Top cells by 2024 robbery count (Weisburd et al. used 20 hot spots).", min=1),
    P("hs_officer_share", "Share of patrol officers assigned to hot spots", 0.0, "float",
      "Hot spots policy", help="0 = random patrol. Weisburd low intensity = 1/3, high = 1/2.",
      min=0, max=1),
    P("hs_time_share", "Share of their time at hot spots", 1.0, "float", "Hot spots policy",
      help="Weisburd low intensity = 0.5, high = 1. The rest of the time they patrol at random.",
      min=0, max=1),
    P("hs_refresh_days", "Re-select hot spots every", 0, "int", "Hot spots policy", unit="days",
      help="0 = fixed hot spots. Otherwise the top cells of the last period's simulated robberies "
           "become the new hot spots (Dallas used 60 days).", min=0),
    P("buffer1_ft", "Inner buffer", 330.0, "float", "Hot spots policy", unit="ft",
      help="Cells within this distance of a hot spot form the inner displacement buffer.", min=0),
    P("buffer2_ft", "Outer buffer", 660.0, "float", "Hot spots policy", unit="ft", min=0),

    # ---------------- feedback loops ----------------
    P("fear_effect", "Fear effect on going out", 0.0, "float", "Feedback loops",
      help="Loop R1. Share in public is multiplied by (1 - this x fear). 0 switches it off.",
      min=0, max=1),
    P("fear_half_rate", "Robberies per day for half fear", 2.0, "float", "Feedback loops",
      unit="per day", help="Fear target = C / (C + this), C = robberies per day.", min=0.001),
    P("fear_delay_days", "Fear adjustment time", 30.0, "float", "Feedback loops", unit="days",
      min=0.01),
    P("desist_days", "Mean offending career", 0.0, "float", "Feedback loops", unit="days",
      help="Loop R2. Offenders leave at 1/this per day and new ones join so that the pool stays "
           "level at the observed robbery rate. 0 switches turnover off.", min=0),
    P("success_effect", "Effect of robbery on recruitment", 0.0, "float", "Feedback loops",
      help="Recruitment x (1 + this x (C / observed C - 1)). Needs turnover on.", min=0),

    # ---------------- ABM only ----------------
    P("activity_nodes", "Activity places per citizen", 4, "int", "ABM settings", scope="abm",
      help="Each citizen gets this many places (Weisburd: 4 plus home), drawn by the place "
           "weights; when out they are at one of them.", min=1, max=50),
    P("outing_hours", "Mean time out per outing", 2.0, "float", "ABM settings", scope="abm",
      unit="hours", help="Citizens leave home and come back: each outing lasts this long on average. "
                         "The share out at any time still equals the watch's share, so the SD model "
                         "is unchanged.", min=0.05),
    P("dwell_hours", "Mean time at one place", 1.0, "float", "ABM settings", scope="abm",
      unit="hours", help="While out, a citizen stays at an activity place this long on average, then "
                         "walks to another of their places (Weisburd: 15 min + U(0, 8 h) at activity "
                         "places).", min=0.05),
    P("replications", "Runs per setting", 3, "int", "ABM settings", scope="abm",
      help="Monte Carlo runs with different seeds; results are averaged.", min=1, max=200),

    # ---------------- SD only ----------------
    P("dt_days", "Time step", 1.0, "float", "SD settings", scope="sd", unit="days",
      help="Integration step. The three watches are averaged within a day.", min=0.001, max=30),
    P("method", "Integration method", "RK2", "choice", "SD settings", scope="sd",
      choices=("Euler", "RK2"), help="RK2 = Heun's method (improved Euler)."),
]

BY_KEY = {p.key: p for p in PARAMS}


def defaults():
    return {p.key: p.default for p in PARAMS}


def full(values):
    """Inputs plus the fixed constants: what the models read."""
    out = dict(FIXED)
    out.update({k: v for k, v in values.items() if k in BY_KEY})
    out["start_date"] = f"{out['sim_year']}-01-01"
    return out


def coerce(key, value):
    p = BY_KEY[key]
    if p.kind == "float":
        v = float(value)
    elif p.kind == "int":
        v = int(float(value))
    elif p.kind == "bool":
        v = value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes", "on")
    elif p.kind == "choice":
        v = type(p.choices[0])(value) if p.choices else value
        if v not in p.choices:
            raise ValueError(f"{p.label}: must be one of {p.choices}")
    else:
        v = str(value)
    if p.min is not None and v < p.min:
        raise ValueError(f"{p.label}: must be at least {p.min}")
    if p.max is not None and v > p.max:
        raise ValueError(f"{p.label}: must be at most {p.max}")
    return v


def validate(values):
    out = defaults()
    for k, v in values.items():
        if k in BY_KEY:
            out[k] = coerce(k, v)
    return out


def save(values, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: values[k] for k in BY_KEY}, f, indent=2)


def load(path):
    with open(path, encoding="utf-8") as f:
        return validate(json.load(f))


# Weisburd et al. (2017) conditions, applied on top of the current settings.
CONDITIONS = {
    "No police": {"patrol_share": 0.0, "hs_officer_share": 0.0},
    "Random patrol": {"hs_officer_share": 0.0},
    "Low intensity": {"hs_officer_share": 1 / 3, "hs_time_share": 0.5},
    "High intensity": {"hs_officer_share": 0.5, "hs_time_share": 1.0},
}
