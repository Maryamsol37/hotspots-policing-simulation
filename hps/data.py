"""Load the district boundary, beats, robberies and staffing; build the shared grid.

Coordinates: everything is in the crime dataset's own X/Y Coordinate system
(Illinois State Plane East, NAD83, US feet, EPSG:3435). The boundary files are
in longitude/latitude, so they are converted with a quadratic fit from the
robbery records that carry both (lat/lon and X/Y); inside one district the fit
error is below 0.01 ft. No GIS packages are needed.
"""
import glob
import json
import math
import os
import urllib.request

import numpy as np
import pandas as pd
from matplotlib.path import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(DATA, "cache")
ROBBERY_CACHE = os.path.join(CACHE, "robberies_all_chicago.csv")
STAFFING = os.path.join(DATA, "Police", "cpd_staffing_by_district_month_2024_2025.csv")
URLS = {
    "district": "https://data.cityofchicago.org/resource/24zt-jpfn.geojson?$where=dist_num='{d}'",
    "beats": "https://data.cityofchicago.org/resource/n9it-hstw.geojson?$where=district='{d}'&$limit=200",
}
ROB_COLS = ["ID", "Date", "Primary Type", "Location Description", "Arrest", "Beat", "District",
            "X Coordinate", "Y Coordinate", "Year", "Latitude", "Longitude"]


# ---------------------------------------------------------------- robberies
def crime_files():
    return sorted(glob.glob(os.path.join(DATA, "Chicago_crimes_*.csv")))


def load_robberies(log=print):
    """All Chicago robberies from data/Chicago_crimes_*.csv, cached as one small CSV."""
    files = crime_files()
    newest = max((os.path.getmtime(f) for f in files), default=0)
    if os.path.exists(ROBBERY_CACHE) and os.path.getmtime(ROBBERY_CACHE) >= newest:
        df = pd.read_csv(ROBBERY_CACHE, dtype=str)
    else:
        if not files:
            raise FileNotFoundError("No data/Chicago_crimes_*.csv files found.")
        frames = []
        for f in files:
            log(f"Reading robberies from {os.path.basename(f)} (first time only)...")
            d = pd.read_csv(f, dtype=str, usecols=lambda c: c in ROB_COLS)
            frames.append(d[d["Primary Type"] == "ROBBERY"])
        df = pd.concat(frames, ignore_index=True)
        os.makedirs(CACHE, exist_ok=True)
        df.to_csv(ROBBERY_CACHE, index=False)
    df["date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
    df["district"] = pd.to_numeric(df["District"], errors="coerce")
    for c in ("X Coordinate", "Y Coordinate", "Latitude", "Longitude"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["arrest"] = df["Arrest"].astype(str).str.lower().eq("true")
    df["loc"] = df["Location Description"].fillna("").str.strip().str.upper()
    return df


def filter_scope(df, scope, street_locations):
    if scope == "street robbery":
        allowed = {s.strip().upper() for s in street_locations.split(",") if s.strip()}
        return df[df["loc"].isin(allowed)]
    return df


# ---------------------------------------------------------------- boundaries
def _geojson(kind, district, log=print):
    name = f"district_{district}.geojson" if kind == "district" else f"district_{district}_beats.geojson"
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        log(f"Downloading {name} from the Chicago Data Portal...")
        os.makedirs(DATA, exist_ok=True)
        urllib.request.urlretrieve(URLS[kind].format(d=district), path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _rings(geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    return [np.asarray(poly[0], dtype=float) for poly in polys]


def lonlat_to_ft_fit(rob, lon0, lat0, lon1, lat1, margin=0.03):
    """Quadratic map lon/lat -> X/Y feet fitted on robbery records near the district."""
    m = (rob["X Coordinate"] > 0) & rob["Latitude"].notna()
    m &= rob["Longitude"].between(lon0 - margin, lon1 + margin) & rob["Latitude"].between(lat0 - margin, lat1 + margin)
    d = rob[m]
    if len(d) < 30:
        d = rob[(rob["X Coordinate"] > 0) & rob["Latitude"].notna()]

    def design(lon, lat):
        lon, lat = np.asarray(lon, float), np.asarray(lat, float)
        return np.column_stack([np.ones_like(lon), lon, lat, lon ** 2, lat ** 2, lon * lat])

    A = design(d["Longitude"], d["Latitude"])
    cx = np.linalg.lstsq(A, d["X Coordinate"].values, rcond=None)[0]
    cy = np.linalg.lstsq(A, d["Y Coordinate"].values, rcond=None)[0]

    def to_ft(lon, lat):
        B = design(lon, lat)
        return B @ cx, B @ cy
    return to_ft


def load_boundaries(district, rob, log=print):
    gd = _geojson("district", district, log)
    feat = None
    for f in gd["features"]:
        props = {k.lower(): v for k, v in (f.get("properties") or {}).items()}
        try:
            if int(float(str(props.get("dist_num", props.get("district", ""))))) == district:
                feat = f
                break
        except ValueError:
            continue
    if feat is None:
        feat = gd["features"][0]
    rings_ll = _rings(feat["geometry"])
    allpts = np.vstack(rings_ll)
    to_ft = lonlat_to_ft_fit(rob, allpts[:, 0].min(), allpts[:, 1].min(),
                             allpts[:, 0].max(), allpts[:, 1].max())
    rings = [np.column_stack(to_ft(r[:, 0], r[:, 1])) for r in rings_ll]

    beats = []
    try:
        gb = _geojson("beats", district, log)
        for f in gb["features"]:
            props = f.get("properties") or {}
            num = str(props.get("beat_num") or props.get("beat") or len(beats))
            br = [np.column_stack(to_ft(r[:, 0], r[:, 1])) for r in _rings(f["geometry"])]
            beats.append((num, br))
    except Exception as e:  # beats are optional
        log(f"Beats not available ({e}); the district is treated as one beat.")
    beats.sort(key=lambda b: b[0])
    return rings, beats, to_ft


def load_streets(to_ft):
    """OpenStreetMap streets, rail and parks (data/streets_osm.json), in X/Y feet.

    Returns a list of (kind, array of points). Empty if the file is missing."""
    path = os.path.join(DATA, "streets_osm.json")
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for feat in json.load(f):
            g = np.asarray(feat.get("g") or [], float)
            if len(g) < 2:
                continue
            x, y = to_ft(g[:, 0], g[:, 1])
            out.append((feat.get("h", ""), np.column_stack([x, y])))
    return out


# ---------------------------------------------------------------- grid
def build_grid(rings, cell_ft):
    pts = np.vstack(rings)
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    ncol = int(math.ceil((pts[:, 0].max() - x0) / cell_ft))
    nrow = int(math.ceil((pts[:, 1].max() - y0) / cell_ft))
    cols, rows = np.meshgrid(np.arange(ncol), np.arange(nrow))
    cx = x0 + (cols.ravel() + 0.5) * cell_ft
    cy = y0 + (rows.ravel() + 0.5) * cell_ft
    inside = np.zeros(cx.size, bool)
    for r in rings:
        inside |= Path(r).contains_points(np.column_stack([cx, cy]))
    idx = np.flatnonzero(inside)
    return dict(x0=x0, y0=y0, nrow=nrow, ncol=ncol, cell=cell_ft,
                row=rows.ravel()[idx], col=cols.ravel()[idx], x=cx[idx], y=cy[idx])


def cell_of(grid, x, y):
    """Index of the inside cell holding each point, or -1."""
    lookup = -np.ones(grid["nrow"] * grid["ncol"], int)
    lookup[grid["row"] * grid["ncol"] + grid["col"]] = np.arange(grid["row"].size)
    c = np.floor((np.asarray(x) - grid["x0"]) / grid["cell"]).astype(int)
    r = np.floor((np.asarray(y) - grid["y0"]) / grid["cell"]).astype(int)
    ok = (c >= 0) & (c < grid["ncol"]) & (r >= 0) & (r < grid["nrow"])
    out = -np.ones(c.size, int)
    out[ok] = lookup[r[ok] * grid["ncol"] + c[ok]]
    return out


def beat_of_cells(grid, beats):
    n = grid["x"].size
    if not beats:
        return np.zeros(n, int), ["all"]
    pts = np.column_stack([grid["x"], grid["y"]])
    out = -np.ones(n, int)
    for i, (_, rings) in enumerate(beats):
        for r in rings:
            out[(out < 0) & Path(r).contains_points(pts)] = i
    if (out < 0).any():  # cells on a beat edge: take the nearest beat centre
        cent = np.array([np.vstack(r).mean(0) for _, r in beats])
        miss = np.flatnonzero(out < 0)
        d = ((pts[miss, None, :] - cent[None, :, :]) ** 2).sum(-1)
        out[miss] = d.argmin(1)
    return out, [b[0] for b in beats]


# ---------------------------------------------------------------- staffing
def load_staffing(district):
    if not os.path.exists(STAFFING):
        return None
    s = pd.read_csv(STAFFING)
    s = s[s["district"] == district].copy()
    s["year"] = s["month"].str[:4].astype(int)
    s["mon"] = s["month"].str[5:7].astype(int)
    return s
