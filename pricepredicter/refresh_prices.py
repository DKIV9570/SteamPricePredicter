"""Daily price refresh: ask ITAD for every game's current Steam price in batches of 200
and append any change to that game's stored history, so the full history never has to be
re-downloaded. ITAD's `timestamp` says when the current price started; a newer timestamp
than the last stored change means the price moved.

A price that changes and changes back between two runs is missed; Steam sales last days,
so a daily run catches practically all of them.

Two Steam apps can map to one ITAD game (an old and a new store page of the same game).
They share one price history: every app of the game gets the same update, and an app whose
copy fell behind is brought up to date from the newest copy.

ITAD stopped tracking the Steam price of some games years ago (their history just ends) and
reports no Steam price for them. Those games are asked of Steam's store API directly, 100
at a time; a price found there is stored like an ITAD one (timestamped with the time of the
check, since Steam doesn't say when the price started).

Games Steam also has no price for (delisted, or turned free) are listed in
data/raw/unavailable.json with the first day the price went missing; the website hides
them once that has lasted a while (export_site.UNAVAILABLE_DAYS). A game whose price comes
back is removed from the list.

    python -m pricepredicter.refresh_prices
"""
import json
from collections import defaultdict

import pandas as pd
from tqdm import tqdm

from .config import ITAD_RAW, RAW, STEAM_SHOP_ID
from .fetch_steam_store import Paced
from .itad import ITADClient

BATCH = 200
STEAM_BATCH = 100  # appdetails takes many appids at once when filtered to price_overview
STEAM_URL = "https://store.steampowered.com/api/appdetails"
UNAVAILABLE = RAW / "unavailable.json"


def _load(appid):
    try:
        return json.loads((ITAD_RAW / f"{appid}.json").read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None  # unreadable file; skipped until it's re-fetched


def _newest(rec) -> pd.Timestamp:
    return pd.Timestamp(rec["history"][0]["timestamp"]) if rec["history"] else pd.Timestamp.min.tz_localize("UTC")


def apply_price(appids: list[int], deal: dict) -> int:
    """Bring every app of one ITAD game up to date with its current Steam deal.
    Returns how many files were written."""
    recs = {a: r for a in appids if (r := _load(a)) is not None}
    if not recs:
        return 0
    base = max(recs.values(), key=_newest)["history"]  # newest first
    ts = pd.Timestamp(deal["timestamp"])
    last = base[0] if base else None
    same_state = last and last["deal"]["price"]["amount"] == deal["price"]["amount"] \
        and last["deal"]["regular"]["amount"] == deal["regular"]["amount"]
    if not (last and (same_state or pd.Timestamp(last["timestamp"]) >= ts)):
        base = [{"timestamp": deal["timestamp"], "shop": deal["shop"],
                 "deal": {"price": deal["price"], "regular": deal["regular"], "cut": deal["cut"]}}] + base
    written = 0
    for appid, rec in recs.items():
        if rec["history"] != base:
            rec["history"] = list(base)
            (ITAD_RAW / f"{appid}.json").write_text(json.dumps(rec), encoding="utf-8")
            written += 1
    return written


def steam_prices(appids: list[int]) -> tuple[dict[int, dict], set[int]]:
    """Ask Steam for the current US price of each app. Returns ({appid: deal in ITAD's
    shape}, appids Steam answered for). An app Steam answered for but gave no price
    (delisted, unpurchasable or free) is in the second set only; an app in a batch whose
    request failed is in neither, so its status stays as it was."""
    client = Paced(interval=1.6)
    now = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    deals, answered = {}, set()
    for i in tqdm(range(0, len(appids), STEAM_BATCH), desc="steam prices"):
        batch = appids[i:i + STEAM_BATCH]
        res = client.get(STEAM_URL, appids=",".join(map(str, batch)), cc="us", filters="price_overview")
        if not isinstance(res, dict):
            continue
        for a in batch:
            v = res.get(str(a))
            if not isinstance(v, dict):
                continue
            answered.add(a)
            po = v.get("data", {}).get("price_overview") if isinstance(v.get("data"), dict) else None
            if not po or po.get("currency") != "USD":
                continue
            deals[a] = {"timestamp": now, "shop": {"id": STEAM_SHOP_ID, "name": "Steam"},
                        "price": {"amount": po["final"] / 100, "amountInt": po["final"], "currency": "USD"},
                        "regular": {"amount": po["initial"] / 100, "amountInt": po["initial"], "currency": "USD"},
                        "cut": po["discount_percent"]}
    return deals, answered


def update_unavailable(missing: set[int], present: set[int], today: str) -> dict:
    cur = json.loads(UNAVAILABLE.read_text()) if UNAVAILABLE.exists() else {}
    cur = {k: v for k, v in cur.items() if int(k) not in present}
    for a in missing:
        cur.setdefault(str(a), today)
    UNAVAILABLE.write_text(json.dumps(dict(sorted(cur.items()))))
    return cur


def main() -> int:
    ids = {int(k): v for k, v in json.loads((RAW / "itad_ids.json").read_text()).items() if v}
    have = {int(p.stem) for p in ITAD_RAW.glob("*.json")}
    by_gid: dict[str, list[int]] = defaultdict(list)
    for appid, gid in ids.items():
        if appid in have:
            by_gid[gid].append(appid)
    gids = list(by_gid)
    client = ITADClient()
    changed = 0
    priced: set[str] = set()
    for i in tqdm(range(0, len(gids), BATCH), desc="prices"):
        res = client._request("POST", "/games/prices/v3",
                              params={"country": "US", "shops": STEAM_SHOP_ID, "deals": "false"},
                              json=gids[i:i + BATCH])
        for item in res:
            deal = next((d for d in item.get("deals") or [] if d["shop"]["id"] == STEAM_SHOP_ID), None)
            if deal is None or item["id"] not in by_gid:
                continue
            priced.add(item["id"])
            changed += apply_price(by_gid[item["id"]], deal)
    itad_changed = changed
    present = {a for g in priced for a in by_gid[g]}
    unpriced = {g: aps for g, aps in by_gid.items() if g not in priced}
    deals, answered = steam_prices(sorted(a for aps in unpriced.values() for a in aps))
    missing = set()
    for g, aps in unpriced.items():
        found = [a for a in aps if a in deals]
        if found:  # apps sharing an ITAD id share one history; any priced app updates all
            changed += apply_price(aps, deals[found[0]])
            present.update(aps)
        else:
            missing.update(a for a in aps if a in answered)
    today = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d")
    unavailable = update_unavailable(missing, present, today)
    print(f"files updated: {changed} ({itad_changed} from ITAD, {changed - itad_changed} from Steam); "
          f"no ITAD price: {sum(map(len, unpriced.values()))}; priced by Steam instead: "
          f"{sum(len(aps) for g, aps in unpriced.items() if any(a in deals for a in aps))}; "
          f"no Steam price either: {len(missing)}; on the unavailable list: {len(unavailable)}")
    return changed


if __name__ == "__main__":
    main()
