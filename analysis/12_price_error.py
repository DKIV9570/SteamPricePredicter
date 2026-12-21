"""Score saved predictions as a price error, in % of the launch price, and print the details
(metric definitions: pricepredicter/scoring.py). The daily job keeps a running scorecard
with the same scoring (pricepredicter/scorecard.py); this script is for digging in.

Games on --unavailable (no Steam price tracked) are left out, since their stored price may
be stale. --provisional also scores sale windows that are open but whose sale has started.

    python analysis/12_price_error.py --snapshots <dir with preds-*/data> --itad <raw/itad>
        [--data-end 2026-12-14] [--provisional] [--unavailable <raw/unavailable.json>]
        [--only 2026-12-16,...] [--worst N] [--show appid,...]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pricepredicter import scoring  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--snapshots", required=True)
ap.add_argument("--itad", required=True)
ap.add_argument("--data-end", default=None, help="last time prices were refreshed (UTC); default now")
ap.add_argument("--provisional", action="store_true", help="also score sale windows that are open but started")
ap.add_argument("--unavailable", default=None, help="raw/unavailable.json: games to leave out")
ap.add_argument("--only", default=None, help="comma-separated snapshot dates to score (default: all)")
ap.add_argument("--worst", type=int, default=0, help="also list the N biggest misses among popular games")
ap.add_argument("--show", default="2638890", help="comma-separated appids to print one by one")
args = ap.parse_args()

data_end = pd.Timestamp(args.data_end, tz="UTC") if args.data_end else pd.Timestamp.now(tz="UTC")
show = {int(a) for a in args.show.split(",") if a}
skip = {int(a) for a in json.loads(Path(args.unavailable).read_text())} if args.unavailable else set()
only = set(args.only.split(",")) if args.only else None
prices = scoring.Prices(args.itad)

frames = []
for sd in sorted(p for p in Path(args.snapshots).glob("preds-*") if (p / "data" / "meta.json").exists()):
    date = sd.name[6:]
    if only and date not in only:
        continue
    meta = json.loads((sd / "data" / "meta.json").read_text(encoding="utf-8"))
    todo = scoring.due(meta, data_end, args.provisional)
    print(f"{sd.name}: snapshot {pd.Timestamp(meta['updated']):%Y-%m-%d %H:%M}Z; scored with prices to "
          f"{data_end:%Y-%m-%d %H:%M}Z: "
          + (", ".join(f"{w} (to {e:%m-%d}{'' if final else ', so far'})" for w, (e, final) in todo.items()) or "none yet"))
    if todo:
        d = scoring.score(sd / "data", prices, {w: e for w, (e, _) in todo.items()}, skip)
        d["snapshot"] = date
        d["final"] = d.window.map(lambda w: todo[w][1])
        frames.append(d)

if not frames:
    sys.exit("no windows to score yet")
d = pd.concat(frames)
pd.set_option("display.width", 220)
for (snap, w), x in d.groupby(["snapshot", "window"]):
    print(f"\n== snapshot {snap}, window {w}{'' if x.final.iloc[0] else ' (so far)'} ==  "
          "(errors in % of launch price; lower is better)")
    print(scoring.table(scoring.summarize(x)))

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
