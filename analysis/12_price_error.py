"""Score saved predictions as a price error, in % of the launch price.

For each snapshot (site/data as archived before a sale) and each window that has closed
by --data-end, compare the forecast with the deepest discount D the game actually reached
in that window (vs launch price; the price in effect at the snapshot counts too).

Metrics, all in percentage points of the launch price (lower is better):
  price_err  CRPS of the forecast distribution of D. Per target cut, how far the predicted
             chance of reaching it was from what happened, summed over the cut axis. For a
             point forecast it equals |predicted cut - actual cut|. It cannot be gamed by
             faking confidence: an honest 50% scores better than a wrong 0% or 100%.
  mean_err   |expected cut - actual cut|. Easy to read but rewards overconfidence;
             shown only for comparison.
Baselines (point forecasts, scored with the same CRPS):
  never      the game is never discounted
  repeat     the game reaches its deepest past cut again (never-discounted: 0)

    python analysis/12_price_error.py --snapshots <dir with preds-*/data> --itad <raw/itad> [--data-end 2026-12-14]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--snapshots", required=True)
ap.add_argument("--itad", required=True)
ap.add_argument("--data-end", default=None, help="last time prices were refreshed (UTC); default now")
ap.add_argument("--worst", type=int, default=0, help="also list the N biggest misses among popular games")
ap.add_argument("--show", default="2638890", help="comma-separated appids to print one by one")
args = ap.parse_args()

MAJOR_SALE_DAYS = 14  # same as pricepredicter.reach: a major sale window = start + 14 days
FIRST = 20             # shallowest published target
CAP = 80               # forecasts go up to 80% off; deeper outcomes count as 80
GRID = np.arange(0.25, CAP, 0.5)  # midpoints of 0.5-point steps over (0, CAP]
STEP = 0.5
data_end = pd.Timestamp(args.data_end, tz="UTC") if args.data_end else pd.Timestamp.now(tz="UTC")
show = {int(a) for a in args.show.split(",") if a}

_hist = {}


def history(appid):
    """[(timestamp, price)] oldest first, or None if we have no ITAD file."""
    if appid not in _hist:
        p = Path(args.itad) / f"{appid}.json"
        if not p.exists():
            _hist[appid] = None
        else:
            h = json.loads(p.read_text(encoding="utf-8"))["history"]
            _hist[appid] = sorted((pd.Timestamp(x["timestamp"]), x["deal"]["price"]["amount"]) for x in h)
    return _hist[appid]


def deepest_cut(appid, lp, t0, end):
    h = history(appid)
    if not h:
        return None
    before = [p for t, p in h if t <= t0]
    if not before:
        return None  # no price known at the snapshot (not yet released)
    low = min([before[-1]] + [p for t, p in h if t0 < t <= end])
    return float(np.clip((1 - low / lp) * 100, 0, CAP))


def exceed_curve(cuts, probs):
    """P(D >= c) on GRID: linear between the published targets (as the site does). Below the
    shallowest target (20% off) the model says nothing, so (0, 20] takes P(D >= 20)."""
    return np.interp(GRID, cuts, probs, left=probs[0], right=probs[-1])


def outcome_curve(cut):
    """1 where the cut c was reached. Cuts shallower than the first target count as no
    discount (the model doesn't forecast them); like the site and the scorecard, 1 point
    short of a target counts as reaching it."""
    if cut < FIRST - 1:
        return np.zeros_like(GRID)
    return (GRID <= cut + 1).astype(float)


def crps(curve, actual):
    return float(((curve - outcome_curve(actual)) ** 2).sum() * STEP)


def point_crps(pred, actual):
    return crps(outcome_curve(pred), actual)


rows = []
snap_dirs = sorted(p for p in Path(args.snapshots).glob("preds-*") if (p / "data" / "meta.json").exists())
for sd in snap_dirs:
    meta = json.loads((sd / "data" / "meta.json").read_text(encoding="utf-8"))
    t0 = pd.Timestamp(meta["updated"])
    cuts = np.array(meta["cuts"], float)
    ends = {"90": t0 + pd.Timedelta(days=90), "180": t0 + pd.Timedelta(days=180),
            "365": t0 + pd.Timedelta(days=365)}
    for name, i in (("next_major", 0), ("second_major", 1)):
        if len(meta["sales"]) > i:
            ends[name] = pd.Timestamp(meta["sales"][i]["start"], tz="US/Pacific") + pd.Timedelta(days=MAJOR_SALE_DAYS)
    closed = {w: e for w, e in ends.items() if e <= data_end}
    print(f"{sd.name}: snapshot {t0:%Y-%m-%d %H:%M}Z; windows closed by {data_end:%Y-%m-%d}: "
          f"{', '.join(f'{w} (to {e:%m-%d})' for w, e in closed.items()) or 'none yet'}")
    if not closed:
        continue
    popular = {r[0] for r in json.loads((sd / "data" / "index.json").read_text(encoding="utf-8"))[:2000]}
    for shard in (sd / "data" / "g").glob("*.json"):
        for appid, rec in json.loads(shard.read_text(encoding="utf-8")).items():
            appid = int(appid)
            for w, end in closed.items():
                wi = meta["windows"].index(w)
                actual = deepest_cut(appid, rec["lp"], t0, end)
                if actual is None or rec["lp"] <= 0:
                    continue
                probs = np.array([1.0 if p is None else p[wi] / 100 for p in rec["p"]])
                curve = exceed_curve(cuts, probs)
                expected = float(curve.sum() * STEP)
                actual_eff = actual if actual >= FIRST - 1 else 0.0
                rows.append({
                    "snapshot": sd.name[6:], "window": w, "appid": appid, "title": rec["t"],
                    "lp": rec["lp"], "popular": appid in popular, "never_disc": rec["ns"] == 0,
                    "actual": actual_eff, "expected": expected,
                    "price_err": crps(curve, actual), "mean_err": abs(expected - actual_eff),
                    "never": point_crps(0.0, actual), "repeat": point_crps(float(min(rec["best"], CAP)), actual),
                })

d = pd.DataFrame(rows)
if d.empty:
    sys.exit("no closed windows to score yet")


def summary(x):
    return pd.Series({
        "games": len(x), "avg actual cut": x.actual.mean(),
        "price_err": x.price_err.mean(), "vs never": x.never.mean(), "vs repeat": x.repeat.mean(),
        "skill vs best baseline": 1 - x.price_err.mean() / min(x.never.mean(), x.repeat.mean()),
        "mean_err (old idea)": x.mean_err.mean()})


pd.set_option("display.width", 220)
for (snap, w), x in d.groupby(["snapshot", "window"]):
    groups = {"all": x, "launch price >= $20": x[x.lp >= 19.99], "top 2000 popular": x[x.popular],
              "never discounted yet": x[x.never_disc]}
    print(f"\n== snapshot {snap}, window {w} ==  (errors in % of launch price; lower is better)")
    res = pd.DataFrame({k: summary(v) for k, v in groups.items()}).T
    print(res.to_string(formatters={"games": "{:,.0f}".format, "skill vs best baseline": "{:+.0%}".format}
                        | {c: "{:.2f}".format for c in res.columns if c not in ("games", "skill vs best baseline")}))

ex = d[d.appid.isin(show)]
if len(ex):
    print("\nexamples:")
    print(ex[["snapshot", "window", "title", "lp", "expected", "actual", "price_err", "mean_err", "never", "repeat"]]
          .to_string(index=False, float_format="{:.2f}".format))

if args.worst:
    for (snap, w), x in d[d.popular].groupby(["snapshot", "window"]):
        print(f"\nbiggest misses, top 2000 popular, {snap} {w}:")
        print(x.nlargest(args.worst, "price_err")[["title", "lp", "expected", "actual", "price_err", "repeat"]]
              .to_string(index=False, float_format="{:.1f}".format))
