"""Experiment 5 data: point patterns from outside the LGCP literature, where DFD-CP's inverse link might fit better.

porto       Taxi pick-ups in Porto, 2013-14 (ECML/PKDD 2015 challenge; Moreira-Matias et al. 2013), as in the Cox-process
            papers of John & Hensman (2018), Donner & Opper (2018) and Aglietti et al. (2019): the first GPS point of
            each trip, inside their box (latitude 41.147-41.18, longitude -8.65 to -8.58).  Trips that start at a taxi
            stand (CALL_TYPE B) are dropped, since stands are point masses (John & Hensman also excluded them);
            20,000 trips are drawn at random (seed 0), as in Donner & Opper (2018).  Window: the box.
porto_all   The same, with all the trips in the box that do not start at a stand (about 500,000; 2013-14).
dc_theft    Washington DC crime incidents in 2023 (opendata.dc.gov), offense THEFT/OTHER (the most common type).
dc_robbery  The same, offense ROBBERY.
            DC window: the city boundary (data/Washington_DC_Boundary.geojson, opendata.dc.gov) if present,
            otherwise the convex hull of all 2023 incidents (provisional: it adds empty area outside the city).
Coordinates are in metres, from latitude and longitude by a local equirectangular projection.

Inputs, in experiments/E5/data/:
    porto_pickups.csv            lon, lat, timestamp, call_type, origin_stand (made from train.csv.zip with --porto_zip)
    Crime_Incidents_in_2023.csv  as downloaded
Outputs, in the same folder and in the format of experiments/E2/data:  <name>_points.csv (x, y), <name>_window.csv
(ring, x, y).
Run (from the repo root):  python experiments/E5/prepare.py [--porto_zip PATH/train.csv.zip]
"""
import os
import io
import json
import zipfile
import argparse

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PORTO_BOX = dict(lat=(41.147, 41.18), lon=(-8.65, -8.58))
N_PORTO = 20_000
DC_OFFENSES = {"dc_theft": "THEFT/OTHER", "dc_robbery": "ROBBERY"}


def project(lon, lat, lon0, lat0, lat_ref):
    """Local equirectangular projection to metres."""
    return np.c_[(np.asarray(lon) - lon0) * 111_320 * np.cos(np.radians(lat_ref)), (np.asarray(lat) - lat0) * 110_574]


def extract_porto(zip_path, out):
    """First GPS point of each trip (the pick-up) from the challenge's train.csv, inside a wide box around Porto."""
    with zipfile.ZipFile(zip_path) as z, z.open("train.csv") as f, open(out, "w") as o:
        o.write("lon,lat,timestamp,call_type,origin_stand\n")
        lines = io.TextIOWrapper(f)
        next(lines)
        for line in lines:
            i = line.find('"[[')
            if i < 0:                                                       # empty trajectory
                continue
            lon, lat = (float(v) for v in line[i + 3:line.find("]", i)].split(","))
            if -8.75 < lon < -8.50 and 41.10 < lat < 41.25:
                f_ = line[:i].split(",")
                o.write(f"{lon},{lat},{f_[5].strip(chr(34))},{f_[1].strip(chr(34))},{f_[3].strip(chr(34))}\n")


def write(name, pts, rings):
    pd.DataFrame(pts, columns=["x", "y"]).to_csv(os.path.join(DATA, f"{name}_points.csv"), index=False)
    pd.DataFrame([(i + 1, x, y) for i, r in enumerate(rings) for x, y in r], columns=["ring", "x", "y"]).to_csv(
        os.path.join(DATA, f"{name}_window.csv"), index=False)
    print(f"{name}: {len(pts)} events, {len(rings)} ring(s)")


def porto():
    P = pd.read_csv(os.path.join(DATA, "porto_pickups.csv"))
    (la0, la1), (lo0, lo1) = PORTO_BOX["lat"], PORTO_BOX["lon"]
    keep = P.lat.between(la0, la1, inclusive="neither") & P.lon.between(lo0, lo1, inclusive="neither") & (P.call_type != "B")
    P = P[keep]
    ref = (la0 + la1) / 2
    box = project([lo0, lo1, lo1, lo0], [la0, la0, la1, la1], lo0, la0, ref)
    write("porto_all", project(P.lon, P.lat, lo0, la0, ref), [box])
    P = P.iloc[np.random.default_rng(0).choice(len(P), N_PORTO, replace=False)]
    write("porto", project(P.lon, P.lat, lo0, la0, ref), [box])


def dc_rings(D, lon0, lat0, ref):
    path = os.path.join(DATA, "Washington_DC_Boundary.geojson")
    if not os.path.exists(path):
        print("DC boundary not found: using the convex hull of all incidents (provisional)")
        xy = project(D.LONGITUDE, D.LATITUDE, lon0, lat0, ref)
        return [xy[ConvexHull(xy).vertices]]
    geo = json.load(open(path))
    feats = geo["features"] if "features" in geo else [geo]
    rings = []
    for f in feats:
        g = f.get("geometry", f)
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        for poly in polys:                                                  # outer ring and holes: even-odd rule
            for ring in poly:
                r = np.asarray(ring, float)
                rings.append(project(r[:, 0], r[:, 1], lon0, lat0, ref))
    return rings


def dc():
    D = pd.read_csv(os.path.join(DATA, "Crime_Incidents_in_2023.csv")).dropna(subset=["LATITUDE", "LONGITUDE"])
    lon0, lat0, ref = D.LONGITUDE.min() - 0.01, D.LATITUDE.min() - 0.01, D.LATITUDE.mean()
    rings = dc_rings(D, lon0, lat0, ref)
    for name, offense in DC_OFFENSES.items():
        d = D[D.OFFENSE == offense]
        write(name, project(d.LONGITUDE, d.LATITUDE, lon0, lat0, ref), rings)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--porto_zip", help="path to the challenge's train.csv.zip (only needed once)")
    args = ap.parse_args()
    if args.porto_zip:
        extract_porto(args.porto_zip, os.path.join(DATA, "porto_pickups.csv"))
    if os.path.exists(os.path.join(DATA, "porto_pickups.csv")):
        porto()
    if os.path.exists(os.path.join(DATA, "Crime_Incidents_in_2023.csv")):
        dc()
