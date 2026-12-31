"""Live Path of Exile 2 asking prices from the official trade site, for Claude to look up.

No sign-in is used. The site limits how often it may be asked; those limits are kept, and when
the site says "wait", nothing more is sent until the wait is over."""
import asyncio
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable

from .config import POE2_LEAGUE

log = logging.getLogger(__name__)

API = "https://www.pathofexile.com/api/trade2"
LISTINGS = 8                   # how many of the cheapest listings are read
SEARCH_GAP_S = 2.5             # the site allows 5 searches in 10 seconds
FETCH_GAP_S = 0.5
PRICE_TOOL = "mcp__heyclaude__poe2_price_check"
MODIFIER_TOOL = "mcp__heyclaude__poe2_find_modifiers"
TOOL_NAMES = [PRICE_TOOL, MODIFIER_TOOL]
_MAX_MODS = 8
_STAT_ID = re.compile(r"[a-z]+\.[a-z0-9_.]+")
_MARKUP = re.compile(r"\[(?:[^\]|]*\|)?([^\]]*)\]")          # [Key|Shown text] or [Shown text]
_NUMBER = re.compile(r"[+-]?\d+(?:\.\d+)?")
_WORD = re.compile(r"[a-z#%]+")

Request = Callable[[str, str, Any], tuple[int, dict, Any]]


class TradeError(Exception):
    """Something Claude should tell the user in a sentence."""


def plain(text: str) -> str:
    return _MARKUP.sub(r"\1", text)


def _shape(text: str) -> str:
    """A modifier line with its numbers taken out: '+92 to maximum Life' -> '# to maximum life'."""
    return " ".join(_WORD.findall(_NUMBER.sub("#", plain(text).lower()).replace("+#", "#")))


def match_stats(groups: list[dict], line: str, limit: int = 5) -> list[dict]:
    """The trade site's search ids for a modifier line as it is written on an item."""
    wanted = _shape(line)
    words = set(wanted.split()) - {"#", "to", "of", "%"}
    scored = []
    for order, group in enumerate(groups):
        for entry in group.get("entries", []):
            shape = _shape(entry.get("text", ""))
            if shape == wanted:
                score = 2.0
            else:
                theirs = set(shape.split()) - {"#", "to", "of", "%"}
                score = len(words & theirs) / max(1, len(words | theirs))
            if score >= 0.6:
                scored.append((-score, order, len(scored), entry))
    return [{"id": e["id"], "text": plain(e["text"]), "type": e.get("type", "")} for *_rank, e in sorted(scored)[:limit]]


def build_query(name: str | None = None, base_type: str | None = None, category: str | None = None,
                stats: list[dict] | None = None) -> dict:
    query: dict[str, Any] = {"status": {"option": "securable"}}        # can be bought at once
    if name:
        query["name"] = str(name)
    if base_type:
        query["type"] = str(base_type)
    filters = []
    for stat in stats or []:
        stat_id = stat.get("id") if isinstance(stat, dict) else None
        if not isinstance(stat_id, str) or not _STAT_ID.fullmatch(stat_id):
            raise TradeError("Each modifier needs an id from poe2_find_modifiers, such as explicit.stat_3299347043.")
        value = {}
        for key in ("min", "max"):
            if stat.get(key) is not None:
                if isinstance(stat[key], bool) or not isinstance(stat[key], (int, float)):
                    raise TradeError(f"The {key} of a modifier must be a number.")
                value[key] = stat[key]
        filters.append({"id": stat_id, "value": value})
    if filters:
        query["stats"] = [{"type": "and", "filters": filters}]
    if category:
        query["filters"] = {"type_filters": {"filters": {"category": {"option": str(category)}}}}
    if len(query) == 1:
        raise TradeError("Say what to look for: a name, a base type, or a category with modifiers.")
    return {"query": query, "sort": {"price": "asc"}}


def _age(indexed: str, now: datetime) -> str:
    try:
        hours = (now - datetime.fromisoformat(indexed.replace("Z", "+00:00"))).total_seconds() / 3600
    except (ValueError, AttributeError):
        return ""
    if hours < 1:
        return "listed in the last hour"
    return f"listed {round(hours)} hours ago" if hours < 48 else f"listed {round(hours / 24)} days ago"


def describe(entry: dict, now: datetime) -> str:
    """One listing as a line of text. The seller is left out."""
    listing, item = entry.get("listing") or {}, entry.get("item") or {}
    price = listing.get("price") or {}
    cost = f"{price.get('amount', '?'):g} {price.get('currency', '?')}" if isinstance(price.get("amount"), (int, float)) \
        else "no price"
    title = " ".join(part for part in (item.get("name"), item.get("typeLine")) if part) or "item"
    facts = [f"item level {item['ilvl']}"] if item.get("ilvl") else []
    if item.get("stackSize", 1) > 1:
        facts.append(f"stack of {item['stackSize']}")
    facts += [word for word in ("corrupted", "mirrored") if item.get(word)]
    mods = [plain(mod.get("description", "") if isinstance(mod, dict) else str(mod))
            for key in ("implicitMods", "explicitMods", "fracturedMods", "desecratedMods", "runeMods")
            for mod in item.get(key) or []]
    line = f"{cost}: {title}"
    if facts:
        line += f" ({', '.join(facts)})"
    if mods:
        line += " | " + "; ".join(m for m in mods[:_MAX_MODS] if m)
    age = _age(listing.get("indexed", ""), now)
    return f"{line} | {age}" if age else line


def _http(method: str, url: str, body: Any = None) -> tuple[int, dict, Any]:
    request = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                     headers={"User-Agent": "HeyClaude-price-check/1.0", "Accept": "application/json",
                                              "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, dict(response.headers), json.loads(response.read())
    except urllib.error.HTTPError as error:
        try:
            data = json.loads(error.read())
        except ValueError:
            data = None
        return error.code, dict(error.headers), data


class Trade:
    def __init__(self, request: Request = _http, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, league: str | None = POE2_LEAGUE) -> None:
        self._request, self._clock, self._sleep, self._league = request, clock, sleep, league
        self._stats: list[dict] | None = None
        self._next = {"search": 0.0, "fetch": 0.0}      # earliest time for the next request of each kind
        self._blocked_until = 0.0
        self._lock = threading.Lock()                   # one lookup at a time

    # ---- what Claude asks for ----------------------------------------------------------

    def price_check(self, name: str | None = None, base_type: str | None = None, category: str | None = None,
                    stats: list[dict] | None = None) -> str:
        query = build_query(name, base_type, category, stats)
        with self._lock:
            league = self._current_league()
            found = self._ask("search", "POST", f"{API}/search/poe2/{urllib.parse.quote(league)}", query)
            ids, total = (found.get("result") or [])[:LISTINGS], found.get("total", 0)
            if not ids:
                return f"Nothing is listed for that in {league} right now. Try fewer or lower modifier requirements."
            fetched = self._ask("fetch", "GET", f"{API}/fetch/{','.join(ids)}?query={found.get('id', '')}&realm=poe2")
        now = datetime.now(timezone.utc)
        lines = [describe(entry, now) for entry in fetched.get("result") or [] if entry]
        return (f"{total} listed in {league}. The {len(lines)} cheapest, as price: item | modifiers | age:\n"
                + "\n".join(lines)
                + "\nThese are asking prices, not sales. The very cheapest are often bait or already sold, so judge "
                  "by where several listings agree.")

    def find_modifiers(self, lines: list[str]) -> str:
        with self._lock:
            if self._stats is None:
                self._stats = self._ask("data", "GET", f"{API}/data/stats").get("result") or []
        out = []
        for line in lines[:12]:
            matches = match_stats(self._stats, str(line))
            out.append(f"{line}:\n" + ("\n".join(f"  {m['id']}  ({m['type']})  {m['text']}" for m in matches)
                                       if matches else "  no match; leave this modifier out"))
        return "\n".join(out)

    # ---- the site ----------------------------------------------------------------------

    def _current_league(self) -> str:
        if not self._league:
            leagues = self._ask("data", "GET", f"{API}/data/leagues").get("result") or []
            if not leagues:
                raise TradeError("The trade site did not name a league.")
            self._league = leagues[0]["id"]             # the current challenge league comes first
        return self._league

    def _ask(self, kind: str, method: str, url: str, body: Any = None) -> dict:
        now = self._clock()
        if now < self._blocked_until:
            raise TradeError(f"The trade site asked to wait; try again in {round(self._blocked_until - now) + 1} seconds.")
        gap = self._next.get(kind, 0.0) - now
        if gap > 0:
            self._sleep(gap)
        self._next[kind] = self._clock() + {"search": SEARCH_GAP_S, "fetch": FETCH_GAP_S}.get(kind, 0.0)
        try:
            status, headers, data = self._request(method, url, body)
        except Exception as exc:
            raise TradeError(f"The trade site could not be reached ({type(exc).__name__}).") from exc
        if status == 429:
            wait = next((int(v) for k, v in headers.items() if k.lower() == "retry-after" and str(v).isdigit()), 60)
            self._blocked_until = self._clock() + wait
            raise TradeError(f"The trade site is limiting requests; try again in {wait} seconds.")
        if status != 200 or not isinstance(data, dict):
            message = (data or {}).get("error", {}).get("message", "") if isinstance(data, dict) else ""
            raise TradeError(f"The trade site refused the search (status {status}). {message}".strip())
        return data


# ---- the tools Claude calls ----------------------------------------------------------

PRICE_DESCRIPTION = (
    "Look up live Path of Exile 2 asking prices on the official trade site. Returns the cheapest listings that can "
    "be bought at once. For a unique give name (and base_type if known). Currency such as Divine or Exalted Orbs "
    "is NOT here (it trades on the currency exchange): for currency rates use a web search of a price tracker "
    "such as poe.ninja and say the figure is a snapshot. For a rare or magic item give category "
    "(e.g. accessory.ring, accessory.amulet, accessory.belt, armour.helmet, armour.chest, armour.gloves, "
    "armour.boots, armour.shield, weapon.bow, weapon.staff, weapon.onemace, weapon.twomace, weapon.crossbow, "
    "weapon.wand, weapon.sceptre, weapon.spear, jewel) or base_type, plus stats: the two to four modifiers that "
    "give the item its value, each {id, min}, with ids from poe2_find_modifiers and min about 85 percent of the "
    "item's own value. If too few results come back, drop a modifier or lower the minimums and search again.")
PRICE_SCHEMA = {"type": "object", "properties": {
    "name": {"type": "string", "description": "Name of a unique item"},
    "base_type": {"type": "string", "description": "Exact base type, e.g. 'Ruby Ring'"},
    "category": {"type": "string"},
    "stats": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "string"}, "min": {"type": "number"}, "max": {"type": "number"}}, "required": ["id"]}}}}
MODIFIER_DESCRIPTION = ("Find the trade-search ids of Path of Exile 2 item modifiers. Give the modifier lines as "
                        "written on the item, e.g. '+92 to maximum Life'. Prefer the explicit id unless the line is "
                        "the item's implicit, rune or desecrated modifier.")
MODIFIER_SCHEMA = {"type": "object", "properties": {"lines": {"type": "array", "items": {"type": "string"}}},
                   "required": ["lines"]}


def handlers(trade: Trade | None = None):
    """(price_check, find_modifiers) as tool handlers. Problems are told to Claude, never raised."""
    trade = trade or Trade()

    def wrap(work: Callable[[dict], str], what: str):
        async def handler(args: dict[str, Any]) -> dict[str, Any]:
            try:
                text = await asyncio.to_thread(work, args or {})
            except TradeError as exc:
                log.info("%s: %s", what, exc)
                return {"content": [{"type": "text", "text": str(exc)}], "is_error": True}
            except Exception as exc:
                log.error("%s failed: %s: %s", what, type(exc).__name__, exc)
                return {"content": [{"type": "text", "text": "The price lookup failed."}], "is_error": True}
            log.info("%s done", what)
            return {"content": [{"type": "text", "text": text}]}
        return handler

    price = wrap(lambda a: trade.price_check(a.get("name"), a.get("base_type"), a.get("category"), a.get("stats")),
                 "PoE2 price check")
    modifiers = wrap(lambda a: trade.find_modifiers([str(line) for line in a.get("lines") or []]), "PoE2 modifier lookup")
    return price, modifiers
