"""Running scorecard: score each archived prediction snapshot once its windows close, and the
forecasts made in the last days before a major sale as soon as it starts (marked "so far"
until it closes; Steam sale prices hold for the whole sale, so that is close to final).
Scoring is pricepredicter.scoring (price error in % of the launch price, vs two baselines).

State, kept in the data bundle: data/raw/scorecard.json
  {"windows": {window: {start, end}} per snapshot seen, "scores": {"<date>|<window>": entry}}
Published: site/data/scorecard.json (per sale: the last snapshot before it, scored on
next_major; the site's footer shows the latest).

    python -m pricepredicter.scorecard needed < asset-names   # which snapshots to download
    python -m pricepredicter.scorecard run <dir with preds-*.tar.gz>
"""
import json
import sys
import tarfile
import tempfile
from pathlib import Path

import pandas as pd

from . import scoring
from .config import ITAD_RAW, RAW, ROOT

STATE = RAW / "scorecard.json"
SITE = ROOT / "site" / "data" / "scorecard.json"
UNAVAILABLE = RAW / "unavailable.json"
EARLY_DAYS = 3  # score a running sale early only from the snapshots of its last few days before it


def early_ok(date: str, start) -> bool:
    return start is not None and (pd.Timestamp(start).date() - pd.Timestamp(date).date()).days <= EARLY_DAYS


def _date(name: str) -> str:
    return name.removeprefix("preds-").removesuffix(".tar.gz")


def load_state() -> dict:
    s = json.loads(STATE.read_text()) if STATE.exists() else {}
    return {"windows": s.get("windows", {}), "scores": s.get("scores", {})}


def todo(state: dict, date: str, now: pd.Timestamp) -> bool:
    """Has this snapshot anything left to score today? Unknown snapshots: yes."""
    ws = state["windows"].get(date)
    if ws is None:
        return True
    for w, se in ws.items():
        entry = state["scores"].get(f"{date}|{w}")
        if entry and entry["final"]:
            continue
        end = pd.Timestamp(se["end"])
        start = pd.Timestamp(se["start"]) if se["start"] else None
        if end <= now or (early_ok(date, start) and start < now):
            return True
    return False


def needed():
    state, now = load_state(), pd.Timestamp.now(tz="UTC")
    for name in sys.stdin.read().split():
        if name.startswith("preds-") and name.endswith(".tar.gz") and todo(state, _date(name), now):
            print(name)


def run(snap_dir: str):
    state, now = load_state(), pd.Timestamp.now(tz="UTC")
    skip = {int(a) for a in json.loads(UNAVAILABLE.read_text())} if UNAVAILABLE.exists() else set()
    prices = scoring.Prices(ITAD_RAW)
    for arc in sorted(Path(snap_dir).glob("preds-*.tar.gz")):
        date = _date(arc.name)
        if not todo(state, date, now):
            continue
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(arc, "r:gz") as tar:
                tar.extractall(tmp, filter="data")
            data = Path(tmp) / "data"
            meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
            state["windows"][date] = {w: {"start": s.isoformat() if s is not None else None, "end": e.isoformat()}
                                      for w, (s, e) in scoring.windows(meta).items()}
            ws = scoring.windows(meta)
            due = {w: (e, final) for w, (e, final) in scoring.due(meta, now, provisional=True).items()
                   if (final or early_ok(date, ws[w][0]))
                   and not (state["scores"].get(f"{date}|{w}") or {}).get("final")}
            if not due:
                continue
            d = scoring.score(data, prices, {w: e for w, (e, _) in due.items()}, skip)
            sales = {("next_major", 0), ("second_major", 1)}
            for w, (end, final) in due.items():
                x = d[d.window == w]
                if x.empty:
                    continue
                sale = next((meta["sales"][i] for n, i in sales if n == w and len(meta["sales"]) > i), None)
                state["scores"][f"{date}|{w}"] = {
                    "snapshot": date, "window": w, "sale": sale, "scored_to": end.isoformat(),
                    "final": final, "groups": scoring.summarize(x)}
                print(f"\n== snapshot {date}, window {w}{'' if final else ' (so far)'}, prices to {end:%Y-%m-%d} ==")
                print(scoring.table(state["scores"][f"{date}|{w}"]["groups"]))
    STATE.write_text(json.dumps(state, indent=1, sort_keys=True))
    publish(state)


def publish(state: dict):
    """Per major sale, the last snapshot taken before it started, scored on next_major."""
    by_sale = {}
    for e in state["scores"].values():
        if e["window"] == "next_major" and e["sale"]:
            key = (e["sale"]["name"], e["sale"]["start"])
            if key not in by_sale or e["snapshot"] > by_sale[key]["snapshot"]:
                by_sale[key] = e
    sales = [{"name": n, "start": s, "snapshot": e["snapshot"], "final": e["final"],
              "scored_to": e["scored_to"], "all": e["groups"].get("all"), "popular": e["groups"].get("popular")}
             for (n, s), e in sorted(by_sale.items(), key=lambda kv: kv[0][1])]
    SITE.parent.mkdir(parents=True, exist_ok=True)
    SITE.write_text(json.dumps({"sales": sales}, separators=(",", ":")))
    print(f"\nscorecard: {len(state['scores'])} scored windows; {len(sales)} sales published")


if __name__ == "__main__":
    {"needed": needed, "run": lambda: run(sys.argv[2])}[sys.argv[1]]()
