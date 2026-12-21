"""Score archived predictions (pricepredicter.snapshot) as a price error, in % of the
launch price.

For a snapshot and a window, compare the forecast with the deepest discount D the game
actually reached in that window (vs launch price; the price in effect at the snapshot counts
too). Metrics, in percentage points of the launch price (lower is better):
  price_err  CRPS of the forecast distribution of D: per target cut, how far the predicted
             chance of reaching it was from what happened, summed over the cut axis. For a
             point forecast it equals |predicted cut - actual cut|. Faking confidence can't
             improve it: an honest 50% scores better than a wrong 0% or 100%.
  mean_err   |expected cut - actual cut|. Easy to read but rewards overconfidence.
Baselines (point forecasts, same CRPS):
  never      the game is never discounted
  repeat     the game reaches its deepest past cut again (never discounted: 0)

A sale window that is open but whose sale has started can be scored early ("so far").
Steam sale prices hold for the whole sale, so that is close to the final score.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

MAJOR_SALE_DAYS = 14  # same as reach: a major sale window ends 14 days after it starts
SALE_START_HOUR = 10  # Steam sales start 10:00 Pacific
FIRST = 20             # shallowest published target
CAP = 80               # forecasts go up to 80% off; deeper outcomes count as 80
STEP = 0.5
GRID = np.arange(STEP / 2, CAP, STEP)  # midpoints of 0.5-point steps over (0, CAP]


class Prices:
    """Steam price histories from the ITAD files: [(timestamp, price)] oldest first."""

    def __init__(self, itad_dir):
        self.dir, self.cache = Path(itad_dir), {}

    def __call__(self, appid):
        if appid not in self.cache:
            p = self.dir / f"{appid}.json"
            if not p.exists():
                self.cache[appid] = None
            else:
                h = json.loads(p.read_text(encoding="utf-8"))["history"]
                self.cache[appid] = sorted((pd.Timestamp(x["timestamp"]), x["deal"]["price"]["amount"]) for x in h)
        return self.cache[appid]


def deepest_cut(hist, lp, t0, end):
    if not hist:
        return None
    before = [p for t, p in hist if t <= t0]
    if not before:
        return None  # no price known at the snapshot (not yet released)
    low = min([before[-1]] + [p for t, p in hist if t0 < t <= end])
    return float(np.clip((1 - low / lp) * 100, 0, CAP))


def exceed_curve(cuts, probs):
    """P(D >= c) on GRID, linear between the published targets (as the site does). Below the
    shallowest target the model says nothing, so (0, 20] takes P(D >= 20)."""
    return np.interp(GRID, cuts, probs, left=probs[0], right=probs[-1])


def outcome_curve(cut):
    """1 where cut c was reached. Cuts shallower than the first target count as no discount
    (the model doesn't forecast them); 1 point short of a target counts as reaching it."""
    if cut < FIRST - 1:
        return np.zeros_like(GRID)
    return (GRID <= cut + 1).astype(float)


def crps(curve, actual):
    return float(((curve - outcome_curve(actual)) ** 2).sum() * STEP)


def point_crps(pred, actual):
    return crps(outcome_curve(pred), actual)


def windows(meta) -> dict[str, tuple[pd.Timestamp | None, pd.Timestamp]]:
    """{window: (sale start or None, window end)} for one snapshot."""
    t0 = pd.Timestamp(meta["updated"])
    out = {d: (None, t0 + pd.Timedelta(days=int(d))) for d in ("90", "180", "365")}
    for name, i in (("next_major", 0), ("second_major", 1)):
        if len(meta["sales"]) > i:
            day = pd.Timestamp(meta["sales"][i]["start"], tz="US/Pacific")
            out[name] = (day + pd.Timedelta(hours=SALE_START_HOUR), day + pd.Timedelta(days=MAJOR_SALE_DAYS))
    return out


def due(meta, data_end, provisional=False) -> dict[str, tuple[pd.Timestamp, bool]]:
    """Windows that can be scored with prices up to data_end: {window: (end used, final?)}."""
    out = {}
    for w, (start, end) in windows(meta).items():
        if end <= data_end:
            out[w] = (end, True)
        elif provisional and start is not None and start < data_end:
            out[w] = (data_end, False)
    return out


def score(snap_data: Path, prices: Prices, todo: dict[str, pd.Timestamp], skip=frozenset()) -> pd.DataFrame:
    """One row per (game, window) for a snapshot's site/data directory."""
    meta = json.loads((snap_data / "meta.json").read_text(encoding="utf-8"))
    t0 = pd.Timestamp(meta["updated"])
    cuts = np.array(meta["cuts"], float)
    popular = {r[0] for r in json.loads((snap_data / "index.json").read_text(encoding="utf-8"))[:2000]}
    rows = []
    for shard in sorted((snap_data / "g").glob("*.json")):
        for appid, rec in json.loads(shard.read_text(encoding="utf-8")).items():
            appid = int(appid)
            if appid in skip or rec["lp"] <= 0:
                continue
            for w, end in todo.items():
                actual = deepest_cut(prices(appid), rec["lp"], t0, end)
                if actual is None:
                    continue
                wi = meta["windows"].index(w)
                probs = np.array([1.0 if p is None else p[wi] / 100 for p in rec["p"]])
                curve = exceed_curve(cuts, probs)
                expected = float(curve.sum() * STEP)
                actual_eff = actual if actual >= FIRST - 1 else 0.0
                rows.append({
                    "window": w, "appid": appid, "title": rec["t"], "lp": rec["lp"],
                    "popular": appid in popular, "never_disc": rec["ns"] == 0,
                    "actual": actual_eff, "expected": expected,
                    "price_err": crps(curve, actual), "mean_err": abs(expected - actual_eff),
                    "never": point_crps(0.0, actual), "repeat": point_crps(float(min(rec["best"], CAP)), actual),
                })
    return pd.DataFrame(rows)


GROUPS = {
    "all": lambda x: x,
    "launch_20": lambda x: x[x.lp >= 19.99],
    "popular": lambda x: x[x.popular],
    "never_discounted": lambda x: x[x.never_disc],
}
GROUP_LABELS = {"all": "all", "launch_20": "launch price >= $20", "popular": "top 2000 popular",
                "never_discounted": "never discounted yet"}


def summarize(x: pd.DataFrame) -> dict:
    """{group: {games, actual, price_err, never, repeat, skill, mean_err}}"""
    out = {}
    for g, f in GROUPS.items():
        y = f(x)
        if y.empty:
            continue
        best = min(y.never.mean(), y.repeat.mean())
        out[g] = {"games": int(len(y)), "actual": round(y.actual.mean(), 2),
                  "price_err": round(y.price_err.mean(), 2), "never": round(y.never.mean(), 2),
                  "repeat": round(y.repeat.mean(), 2),
                  "skill": round(1 - y.price_err.mean() / best, 3) if best > 0 else None,
                  "mean_err": round(y.mean_err.mean(), 2)}
    return out


def table(summary: dict) -> str:
    res = pd.DataFrame(summary).T.rename(index=GROUP_LABELS)
    return res.to_string(formatters={"games": "{:,.0f}".format, "skill": "{:+.0%}".format}
                         | {c: "{:.2f}".format for c in res.columns if c not in ("games", "skill")})
