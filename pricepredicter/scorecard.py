"""Running scorecard: score each archived prediction snapshot once its windows close, and the
forecasts made in the last days before a major sale as soon as it starts (marked "so far"
until it closes; Steam sale prices hold for the whole sale, so that is close to final).
Scoring is pricepredicter.scoring (price error in % of the launch price, vs two baselines).

State, kept in the data bundle: data/raw/scorecard.json
  {"windows": {window: {start, end}} per snapshot seen, "scores": {"<date>|<window>": entry}}
Published: site/api/scorecard.json, a public JSON interface (README, "Data API"): per sale,
the last snapshot before it, scored on next_major. The site's footer shows the latest.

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
SITE = ROOT / "site" / "api" / "scorecard.json"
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
        try:
            score_one(state, arc, date, now, skip, prices)
        except Exception as e:  # noqa: BLE001 - one bad snapshot mustn't stop the rest
            print(f"{arc.name}: scoring failed: {e!r}")
    STATE.write_text(json.dumps(state, indent=1, sort_keys=True))
    publish(state)


def score_one(state, arc, date, now, skip, prices):
    """Score whatever is due in one snapshot archive into state."""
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
            return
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


SALE_LABELS = {
    "zh": {"summer": "夏促", "winter": "冬促", "autumn": "秋促", "spring": "春促",
           "lunar_new_year": "春节促销", "halloween": "万圣节促销"},
    "en": {"summer": "Summer Sale", "winter": "Winter Sale", "autumn": "Autumn Sale", "spring": "Spring Sale",
           "lunar_new_year": "Lunar New Year Sale", "halloween": "Halloween Sale"},
}
GROUP_KEYS = ("all", "launch_20", "popular", "never_discounted")


def _label(lang, name, start):
    return f"{start[:4]} {SALE_LABELS[lang].get(name, name)}" if lang == "en" else \
        f"{start[:4]} 年{SALE_LABELS[lang].get(name, '大促')}"


def _group(g: dict | None) -> dict | None:
    if not g:
        return None
    return {"games": g["games"], "model": g["price_err"], "repeat": g["repeat"], "never": g["never"],
            "skill": g["skill"], "actual_cut": g["actual"]}


def _headline(sale: dict) -> dict:
    a, p = sale["groups"]["all"], sale["groups"].get("popular")
    so_zh, so_en = ("（进行中）", " (in progress)") if sale["status"] == "provisional" else ("", "")
    zh = (f"{sale['label']['zh']}{so_zh}：预测价格平均偏差首发价的 {a['model']:.1f}%，"
          f"照搬每款游戏历史最低折扣是 {a['repeat']:.1f}%")
    en = (f"{sale['label']['en']}{so_en}: average price error {a['model']:.1f}% of launch price, "
          f"vs {a['repeat']:.1f}% for repeating each game's deepest past discount")
    if p:
        zh += f"；最受关注的 2,000 款游戏 {p['model']:.1f}%（{p['repeat']:.1f}%）"
        en += f"; {p['model']:.1f}% ({p['repeat']:.1f}%) on the 2,000 most-waitlisted games"
    return {"zh": zh, "en": en}


def publish(state: dict):
    """site/api/scorecard.json: per major sale, the last snapshot taken before it started,
    scored on next_major. A stable public interface: see the README's "Data API" section;
    add fields freely, but bump "schema" before renaming or removing one."""
    by_sale = {}
    for e in state["scores"].values():
        if e["window"] == "next_major" and e["sale"]:
            key = (e["sale"]["name"], e["sale"]["start"])
            if key not in by_sale or e["snapshot"] > by_sale[key]["snapshot"]:
                by_sale[key] = e
    sales = []
    for (name, start), e in sorted(by_sale.items(), key=lambda kv: kv[0][1]):
        groups = {k: _group(e["groups"].get(k)) for k in GROUP_KEYS if e["groups"].get(k)}
        if "all" not in groups:
            continue
        sale = {"sale": name, "start": start,
                "label": {"zh": _label("zh", name, start), "en": _label("en", name, start)},
                "status": "final" if e["final"] else "provisional",
                "forecast_date": e["snapshot"], "prices_through": e["scored_to"][:10], "groups": groups}
        sale["headline"] = _headline(sale)
        sales.append(sale)
    final = [x for x in sales if x["status"] == "final"]
    overall = None
    if final:
        n = sum(x["groups"]["all"]["games"] for x in final)
        avg = {k: round(sum(x["groups"]["all"][k] * x["groups"]["all"]["games"] for x in final) / n, 2)
               for k in ("model", "repeat", "never")}
        overall = {"sales": len(final), "forecasts": n, **avg,
                   "skill": round(1 - avg["model"] / min(avg["repeat"], avg["never"]), 3)}
    out = {
        "schema": 1,
        "updated": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%MZ"),
        "project": {"name": {"zh": "等不等", "en": "Wait or Buy"},
                    "site": "https://dkiv9570.github.io/SteamPricePredicter/",
                    "repo": "https://github.com/DKIV9570/SteamPricePredicter"},
        "metric": {
            "name": "price_error", "unit": "% of launch price", "lower_is_better": True,
            "zh": "平均价格误差：预测的最低价和大促期间实际最低价的差距，占首发价的百分比（按 CRPS 计，不奖励硬装有把握）",
            "en": "Average price error: forecast vs actual lowest price during the sale, in % of launch price "
                  "(CRPS, which doesn't reward false confidence)"},
        "baselines": {
            "repeat": {"zh": "照搬这款游戏历史最低折扣", "en": "repeat the game's deepest past discount"},
            "never": {"zh": "一律猜不打折", "en": "assume no discount"}},
        "groups": {"all": {"zh": "全部游戏", "en": "all games"},
                   "launch_20": {"zh": "首发价 ≥ $20", "en": "launch price >= $20"},
                   "popular": {"zh": "最受关注的 2,000 款", "en": "2,000 most-waitlisted"},
                   "never_discounted": {"zh": "还没打过折的游戏", "en": "not yet discounted"}},
        "latest": sales[-1] if sales else None,
        "overall": overall,
        "sales": sales,
    }
    SITE.parent.mkdir(parents=True, exist_ok=True)
    SITE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nscorecard: {len(state['scores'])} scored windows; {len(sales)} sales published to {SITE.name}")
    if sales:
        print(sales[-1]["headline"]["en"])


if __name__ == "__main__":
    {"needed": needed, "run": lambda: run(sys.argv[2])}[sys.argv[1]]()
