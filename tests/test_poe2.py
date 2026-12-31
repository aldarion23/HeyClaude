import pytest

from heyclaude import poe2
from heyclaude.claude_link import FREE_TOOLS, decide

STATS = [{"id": "explicit", "entries": [
    {"id": "explicit.stat_3299347043", "text": "+# to maximum Life", "type": "explicit"},
    {"id": "explicit.stat_3372524247", "text": "+#% to Fire Resistance", "type": "explicit"},
    {"id": "explicit.stat_1315743832", "text": "#% increased [Thorns|Thorns] damage", "type": "explicit"},
    {"id": "explicit.stat_681332047", "text": "#% increased Attack Speed", "type": "explicit"}]},
    {"id": "implicit", "entries": [{"id": "implicit.stat_3299347043", "text": "+# to maximum Life", "type": "implicit"}]}]

LISTING = {"id": "abc", "listing": {"indexed": "2026-12-27T18:02:38Z", "price": {"type": "~b/o", "amount": 1.5, "currency": "divine"},
                                    "account": {"name": "Someone#1234"}},
           "item": {"name": "Doom Loop", "typeLine": "Ruby Ring", "baseType": "Ruby Ring", "rarity": "Rare", "ilvl": 82,
                    "corrupted": True,
                    "implicitMods": [{"description": "+25% to [Resistances|Fire Resistance]"}],
                    "explicitMods": [{"description": "+92 to maximum Life"}, {"description": "18% increased [Thorns|Thorns] damage"}]}}


class FakeSite:
    """Answers like the trade site; records every request and the pauses between them."""

    def __init__(self, total=37, ids=("a", "b", "c"), status=200, headers=None):
        self.calls, self.slept, self.now = [], [], 1000.0
        self.total, self.ids, self.status, self.headers = total, list(ids), status, headers or {}

    def request(self, method, url, body=None):
        self.calls.append((method, url, body))
        if self.status != 200:
            return self.status, self.headers, {"error": {"message": "Rate limit exceeded"}}
        if url.endswith("/data/leagues"):
            return 200, {}, {"result": [{"id": "Conquerors of Wraeclast"}, {"id": "Standard"}]}
        if url.endswith("/data/stats"):
            return 200, {}, {"result": STATS}
        if "/search/" in url:
            return 200, {}, {"id": "QUERY1", "total": self.total, "result": self.ids}
        if "/fetch/" in url:
            wanted = url.split("/fetch/")[1].split("?")[0].split(",")
            return 200, {}, {"result": [LISTING | {"id": i} for i in wanted]}
        raise AssertionError(url)

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(round(seconds, 2))
        self.now += seconds


def _trade(site, league=None):
    return poe2.Trade(request=site.request, clock=site.clock, sleep=site.sleep, league=league)


# ---- reading modifiers ------------------------------------------------------------

def test_modifier_text_loses_its_game_markup():
    assert poe2.plain("18% increased [Thorns|Thorns] damage") == "18% increased Thorns damage"
    assert poe2.plain("+25% to [Resistances|Fire Resistance]") == "+25% to Fire Resistance"
    assert poe2.plain("Gain [Rage] on hit") == "Gain Rage on hit"


def test_a_modifier_line_from_an_item_finds_its_search_id():
    found = poe2.match_stats(STATS, "+92 to maximum Life")
    assert found[0] == {"id": "explicit.stat_3299347043", "text": "+# to maximum Life", "type": "explicit"}
    assert found[1]["type"] == "implicit"


def test_markup_and_numbers_do_not_matter_when_matching():
    assert poe2.match_stats(STATS, "18% increased thorns damage")[0]["id"] == "explicit.stat_1315743832"
    assert poe2.match_stats(STATS, "+31% to fire resistance")[0]["id"] == "explicit.stat_3372524247"


def test_a_line_that_matches_nothing_finds_nothing():
    assert poe2.match_stats(STATS, "grants a pony") == []


# ---- building the search ----------------------------------------------------------

def test_a_unique_is_searched_by_name():
    query = poe2.build_query(name="Doom Loop", base_type="Ruby Ring")
    assert query == {"query": {"status": {"option": "securable"}, "name": "Doom Loop", "type": "Ruby Ring"},
                     "sort": {"price": "asc"}}


def test_a_rare_is_searched_by_category_and_modifiers():
    query = poe2.build_query(category="accessory.ring", stats=[{"id": "explicit.stat_3299347043", "min": 80},
                                                               {"id": "explicit.stat_3372524247", "min": 20, "max": 30}])
    assert query["query"]["filters"] == {"type_filters": {"filters": {"category": {"option": "accessory.ring"}}}}
    assert query["query"]["stats"] == [{"type": "and", "filters": [
        {"id": "explicit.stat_3299347043", "value": {"min": 80}},
        {"id": "explicit.stat_3372524247", "value": {"min": 20, "max": 30}}]}]


def test_a_search_for_nothing_in_particular_is_refused():
    with pytest.raises(poe2.TradeError):
        poe2.build_query()


@pytest.mark.parametrize("bad", [[{"id": "life", "min": 5}], [{"min": 5}], [{"id": "explicit.stat_1", "min": "lots"}]])
def test_a_malformed_modifier_filter_is_refused(bad):
    with pytest.raises(poe2.TradeError):
        poe2.build_query(category="accessory.ring", stats=bad)


# ---- talking to the trade site -----------------------------------------------------

def test_a_price_check_reports_the_cheapest_listings():
    site = FakeSite()
    report = _trade(site).price_check(name="Doom Loop")
    assert "37 listed" in report and "Conquerors of Wraeclast" in report
    assert report.count("1.5 divine") == 3
    assert "Doom Loop Ruby Ring" in report and "item level 82" in report and "corrupted" in report
    assert "+92 to maximum Life" in report and "18% increased Thorns damage" in report
    assert "asking prices" in report
    assert "Someone" not in report                                # sellers are not read out
    search = next(c for c in site.calls if "/search/" in c[1])
    assert search[0] == "POST" and search[1].endswith("/search/poe2/Conquerors%20of%20Wraeclast")
    fetch = next(c for c in site.calls if "/fetch/" in c[1])
    assert fetch[1].endswith("/fetch/a,b,c?query=QUERY1&realm=poe2")


def test_only_the_first_listings_are_fetched():
    site = FakeSite(ids=[str(i) for i in range(40)])
    _trade(site).price_check(base_type="Divine Orb")
    fetch = next(c for c in site.calls if "/fetch/" in c[1])
    assert len(fetch[1].split("/fetch/")[1].split("?")[0].split(",")) == poe2.LISTINGS


def test_nothing_listed_is_said_plainly():
    site = FakeSite(total=0, ids=[])
    assert "Nothing is listed" in _trade(site).price_check(name="Doom Loop")
    assert not any("/fetch/" in c[1] for c in site.calls)


def test_the_league_is_asked_once_and_a_configured_league_is_not_asked_at_all():
    site = FakeSite()
    trade = _trade(site)
    trade.price_check(name="A")
    trade.price_check(name="B")
    assert sum(c[1].endswith("/data/leagues") for c in site.calls) == 1
    site2 = FakeSite()
    _trade(site2, league="Standard").price_check(name="A")
    assert not any(c[1].endswith("/data/leagues") for c in site2.calls)
    assert any(c[1].endswith("/search/poe2/Standard") for c in site2.calls)


def test_searches_are_spaced_out_to_respect_the_sites_limit():
    site = FakeSite()
    trade = _trade(site, league="Standard")
    trade.price_check(name="A")
    trade.price_check(name="B")
    assert poe2.SEARCH_GAP_S in site.slept or any(s > poe2.SEARCH_GAP_S - 0.5 for s in site.slept)


def test_when_the_site_says_wait_it_is_not_asked_again_until_then():
    site = FakeSite(status=429, headers={"Retry-After": "60"})
    trade = _trade(site, league="Standard")
    with pytest.raises(poe2.TradeError, match="60 seconds"):
        trade.price_check(name="A")
    asked = len(site.calls)
    site.status = 200
    with pytest.raises(poe2.TradeError, match="wait"):
        trade.price_check(name="A")
    assert len(site.calls) == asked                               # no request went out
    site.now += 61
    assert "listed" in trade.price_check(name="A")


def test_modifier_lookup_answers_for_several_lines_with_one_download():
    site = FakeSite()
    trade = _trade(site)
    text = trade.find_modifiers(["+92 to maximum Life", "grants a pony"])
    trade.find_modifiers(["18% increased Attack Speed"])
    assert "explicit.stat_3299347043" in text and "no match" in text
    assert sum(c[1].endswith("/data/stats") for c in site.calls) == 1


# ---- the tools Claude calls --------------------------------------------------------

def test_price_lookups_need_no_spoken_yes():
    for tool in poe2.TOOL_NAMES:
        assert tool in FREE_TOOLS and decide(tool, {}) == "allow"


async def test_a_failed_lookup_is_reported_to_claude_not_raised():
    site = FakeSite(status=429, headers={"Retry-After": "30"})
    price, _modifiers = poe2.handlers(_trade(site, league="Standard"))
    result = await price({"name": "Doom Loop"})
    assert result["is_error"] is True and "30 seconds" in result["content"][0]["text"]


async def test_the_price_tool_passes_its_arguments_on():
    site = FakeSite()
    price, modifiers = poe2.handlers(_trade(site, league="Standard"))
    result = await price({"category": "accessory.ring", "stats": [{"id": "explicit.stat_3299347043", "min": 80}]})
    assert "listed" in result["content"][0]["text"]
    body = next(c for c in site.calls if "/search/" in c[1])[2]
    assert body["query"]["stats"][0]["filters"][0]["value"] == {"min": 80}
    found = await modifiers({"lines": ["+92 to maximum Life"]})
    assert "explicit.stat_3299347043" in found["content"][0]["text"]
