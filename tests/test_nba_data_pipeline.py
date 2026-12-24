"""Unit test suite for the NBA Data Pipeline (nba_toolkit)."""

import pytest
from nba_toolkit import (
    Config,
    NBAClient,
    ResponseCache,
    SmartSession,
    clock_to_seconds,
    current_season,
    is_garbage_time,
    normalize_season,
    previous_season,
)
from nba_toolkit.catalog import get_endpoint, stats_endpoints, live_endpoints


def test_nba_client_initialization():
    client = NBAClient()
    assert client is not None
    assert isinstance(client.config, Config)
    assert isinstance(client.session, SmartSession)
    assert hasattr(client, "box_score")
    assert hasattr(client, "league_player_stats")
    assert hasattr(client, "league_team_stats")
    assert hasattr(client, "pbp_possessions")
    assert hasattr(client, "schedule")


def test_season_utilities():
    assert normalize_season("2024-25") == "2024-25"
    assert normalize_season("2025") == "2025-26"

    cs = current_season()
    assert len(cs) == 7 and cs[4] == "-"

    ps = previous_season()
    assert len(ps) == 7 and ps[4] == "-"


def test_endpoint_catalog():
    # Introspective discovery of stats endpoints
    stats_eps = stats_endpoints()
    assert len(stats_eps) > 50
    assert "leaguedashplayerstats" in stats_eps
    assert "boxscoretraditionalv2" in stats_eps

    # Live endpoints
    live_eps = live_endpoints()
    assert len(live_eps) > 0

    # Endpoint resolution with fuzzy case matching
    ep = get_endpoint("LeagueDashPlayerStats")
    assert ep.name == "leaguedashplayerstats"
    param_names = [p.name for p in ep.params]
    assert "per_mode_detailed" in param_names


def test_pbp_utilities():
    # Clock conversion
    assert clock_to_seconds("12:00") == 720
    assert clock_to_seconds("0:00") == 0
    assert clock_to_seconds("5:30") == 330

    # Garbage time detection: (period, clock_seconds, margin)
    # Q4, 2:00 left (120s), 30 point margin -> Garbage time
    assert is_garbage_time(period=4, clock_seconds=120, margin=30) is True
    # Q4, 2:00 left, 5 point margin -> Crunch time (NOT garbage)
    assert is_garbage_time(period=4, clock_seconds=120, margin=5) is False
    # Q2, 30 point margin -> Not garbage (too early)
    assert is_garbage_time(period=2, clock_seconds=300, margin=30) is False


def test_cache_and_config(tmp_path):
    cache_dir = tmp_path / "cache"
    cfg = Config(cache_dir=cache_dir)
    assert not cfg.cache_dir.exists()
    cache = ResponseCache(cfg.cache_dir)
    try:
        assert cfg.cache_dir.exists()
        assert cache.path.exists()
    finally:
        cache.close()
    assert cfg.read_timeout > 0
    assert cfg.connect_timeout > 0
    assert cfg.max_retries >= 1


def test_football_com_parser_snapshots_and_main_spread_fallback(tmp_path):
    """Verify _parse_football_com_payload selects closest-to-50/50 spread & snapshots 2way/spread opens."""
    import json
    from nba_toolkit import NBAClient

    client = NBAClient(cache_dir=str(tmp_path / "cache"))
    ev_id = "sr:match:999001"
    base_payload = {
        "data": {
            "tournaments": [
                {
                    "events": [
                        {
                            "eventId": ev_id,
                            "estimateStartTime": 1794787200000,
                            "homeTeamName": "Boston Celtics",
                            "awayTeamName": "Dallas Mavericks",
                            "markets": [
                                {
                                    "id": "219",
                                    "outcomes": [
                                        {"id": "4", "desc": "Home", "odds": "1.45"},
                                        {"id": "5", "desc": "Away", "odds": "2.80"},
                                    ],
                                },
                                {
                                    "id": "223",
                                    "specifier": "hcp=-4.5",
                                    "favourite": 0,
                                    "outcomes": [
                                        {"id": "1714", "desc": "Home -4.5", "odds": "1.55"},
                                        {"id": "1715", "desc": "Away +4.5", "odds": "2.45"},
                                    ],
                                },
                                {
                                    "id": "223",
                                    "specifier": "hcp=-7.5",
                                    "favourite": 0,
                                    "outcomes": [
                                        {"id": "1714", "desc": "Home -7.5", "odds": "1.91"},
                                        {"id": "1715", "desc": "Away +7.5", "odds": "1.90"},
                                    ],
                                },
                                {
                                    "id": "225",
                                    "specifier": "total=225.5",
                                    "outcomes": [
                                        {"id": "12", "desc": "Over 225.5", "odds": "1.90"},
                                        {"id": "13", "desc": "Under 225.5", "odds": "1.90"},
                                    ],
                                },
                            ],
                        }
                    ]
                }
            ]
        }
    }

    df1 = client._parse_football_com_payload(base_payload)
    sp1 = df1[df1["market"] == "spread"]
    assert bool(sp1.loc[sp1["home_spread"] == -7.5, "is_main_line"].iloc[0]) is True
    assert bool(sp1.loc[sp1["home_spread"] == -4.5, "is_main_line"].iloc[0]) is False

    # Persisted opening snapshots survive line movement on second parse
    moved_payload = json.loads(json.dumps(base_payload))
    moved_mkts = moved_payload["data"]["tournaments"][0]["events"][0]["markets"]
    moved_mkts[0]["outcomes"][0]["odds"] = "1.55"
    moved_mkts[0]["outcomes"][1]["odds"] = "2.50"
    moved_mkts[2]["specifier"] = "hcp=-5.5"
    df2 = client._parse_football_com_payload(moved_payload)

    row_2w = df2[df2["market"] == "2way"].iloc[0]
    assert row_2w["home_odds"] == 1.55
    assert row_2w["open_home_odds"] == 1.45
    assert row_2w["open_away_odds"] == 2.80

    row_sp_main = df2[(df2["market"] == "spread") & (df2["is_main_line"])].iloc[0]
    assert row_sp_main["home_spread"] == -5.5
    assert row_sp_main["open_home_spread"] == -7.5
    assert row_sp_main["open_away_spread"] == 7.5


def test_fetch_injuries_blank_abbreviation_and_lineup_suspension(monkeypatch):
    """Verify ESPN blank abbreviation fallback via team ID and lineup suspension handling."""
    import json
    from types import SimpleNamespace
    import pandas as pd
    import nba_toolkit.feed as feed_mod
    import nba_toolkit.lineups as lineups_mod
    import nba_toolkit.minutes as minutes_mod

    payload = {
        "injuries": [
            {
                "id": "26",
                "displayName": "Utah Jazz",
                "abbreviation": "",
                "injuries": [
                    {
                        "status": "Out",
                        "shortComment": "Ruled out",
                        "athlete": {
                            "id": "99",
                            "displayName": "Jazz Forward",
                            "position": {"abbreviation": "SF"},
                            "team": {"abbreviation": ""},
                        },
                        "details": {"type": "Knee", "detail": "Soreness", "side": "Left", "returnDate": "TBD"},
                    }
                ],
            }
        ]
    }
    fake_session = SimpleNamespace(fetch=lambda url: SimpleNamespace(text=json.dumps(payload)))
    inj_df = feed_mod.fetch_injuries(fake_session)
    assert len(inj_df) == 1
    assert inj_df.iloc[0]["team_abbreviation"] == "UTA"

    assert lineups_mod._norm_player("Gary Trent Jr.") == "gary trent"
    assert lineups_mod._norm_player("Luka Dončić") == "luka doncic"

    # fetch_lineups should promote backup when starter has status Suspension
    monkeypatch.setattr(
        lineups_mod,
        "fetch_depth_chart",
        lambda session, tri: pd.DataFrame([
            {"team": "BOS", "team_name": "Boston Celtics", "player": "Guard Suspended", "player_id": "1", "position": "PG", "depth_rank": 1, "injury_status": "Suspension", "injury_detail": "Suspended 1 game"},
            {"team": "BOS", "team_name": "Boston Celtics", "player": "Backup Guard", "player_id": "2", "position": "PG", "depth_rank": 2, "injury_status": "Active", "injury_detail": ""},
        ]),
    )
    sb_session = SimpleNamespace(fetch=lambda url: SimpleNamespace(text='{"scoreboard": {"games": []}}'))
    lu_df = lineups_mod.fetch_lineups(sb_session, team="BOS", include_minutes=False)
    assert "Backup Guard" in set(lu_df["player"])
    assert "Guard Suspended" not in set(lu_df["player"])

    # MinutesProjector min_curr_for_prior=5.0 keeps 6-game current L10 sample instead of overwriting with prior
    mp = minutes_mod.MinutesProjector(SimpleNamespace())
    target = {}
    curr_l10 = {
        "resultSets": [
            {
                "headers": ["PLAYER_NAME", "TEAM_ABBREVIATION", "GP", "MIN", "PTS"],
                "rowSet": [["Test Guard", "BOS", 6, 32.0, 20.0]],
            }
        ]
    }
    prev_l10 = {
        "resultSets": [
            {
                "headers": ["PLAYER_NAME", "TEAM_ABBREVIATION", "GP", "MIN", "PTS"],
                "rowSet": [["Test Guard", "BOS", 10, 18.0, 9.0]],
            }
        ]
    }
    mp._parse_stats_into_lookup(curr_l10, target, min_curr_for_prior=5.0)
    mp._parse_stats_into_lookup(prev_l10, target, min_curr_for_prior=5.0)
    assert target["test guard"]["min"] == 32.0


def test_pbp_event_margin_and_transport_stale_and_headers(tmp_path):
    """Verify _event_margin uses score_margin, domain headers set Referer/Origin, and stale cache flags propagate."""
    import hashlib
    from types import SimpleNamespace
    from nba_toolkit import NBAClient
    from nba_toolkit.pbp import _event_margin
    from nba_toolkit.transport import NBAUnavailableError, RequestsBackend

    assert _event_margin(SimpleNamespace(score_margin="-14")) == -14
    assert _event_margin(SimpleNamespace(margin=8)) == 8
    assert _event_margin(SimpleNamespace()) == 0

    rb = RequestsBackend()
    fc_hdrs = rb.headers_for("www.football.com", {})
    assert fc_hdrs["Referer"] == "https://www.football.com/"
    assert fc_hdrs["Origin"] == "https://www.football.com"
    espn_hdrs = rb.headers_for("site.web.api.espn.com", {})
    assert espn_hdrs["Referer"] == "https://www.espn.com/"

    client = NBAClient(cache_dir=str(tmp_path / "cache"))
    test_url = "https://stats.nba.com/stats/leaguedashteamstats?Season=2026-27"
    key = hashlib.sha256(test_url.encode()).hexdigest()
    client.session.cache.set(key, test_url, 200, '{"resultSets":[]}', ttl=-10.0)

    def _boom(*args, **kwargs):
        raise NBAUnavailableError("offline network")

    client.session._fetch_network = _boom  # type: ignore[method-assign]
    res = client.session.fetch(test_url)
    assert res.from_cache is True
    assert res.stale is True
    assert client.session.metrics.last_request.get("stale") is True


def test_team_id_aliases_negative_guards_and_sibling_resolvers():
    """Verify canonical team aliases resolve accurately without introducing false positives."""
    from nba_api.stats.static import teams as static_teams
    import nba_toolkit.feed as feed_mod
    import nba_toolkit.lineups as lineups_mod

    # All 30 canonical NBA teams resolve identically by full_name, tricode, nickname, and numeric ID
    all_teams = static_teams.get_teams()
    assert len(all_teams) == 30
    for t in all_teams:
        tid = int(t["id"])
        assert NBAClient.team_id(tid) == tid
        assert NBAClient.team_id(str(tid)) == tid
        assert NBAClient.team_id(t["abbreviation"]) == tid
        assert NBAClient.team_id(t["full_name"]) == tid
        assert NBAClient.team_id(t["nickname"]) == tid

    # Real-world external feed aliases (NBA schedule, Football.com/Sportradar, ESPN)
    assert NBAClient.team_id("LA Clippers") == 1610612746
    assert NBAClient.team_id("L.A. Clippers") == 1610612746
    assert NBAClient.team_id("LA Lakers") == 1610612747
    assert NBAClient.team_id("L.A. Lakers") == 1610612747
    assert NBAClient.team_id("Portland Blazers") == 1610612757
    assert NBAClient.team_id("Phila 76ers") == 1610612755
    assert NBAClient.team_id("WSH") == 1610612764
    assert NBAClient.team_id("GS") == 1610612744

    # Negative guards: blank, short substrings, exhibition/G-League teams must NOT falsely match
    for invalid in ("", "   ", "a", "la", "no", "London Lions", "San Diego Clippers", "Maine Celtics"):
        with pytest.raises(KeyError):
            NBAClient.team_id(invalid)

    # Sibling resolvers (feed.py & lineups.py) stay consistent with LA Clippers
    espn_id, abbr, full_name, tid = lineups_mod.resolve_espn_team("LA Clippers")
    assert (espn_id, abbr, full_name, tid) == ("12", "LAC", "Los Angeles Clippers", 1610612746)
    with pytest.raises(ValueError):
        lineups_mod.resolve_espn_team("   ")

    lac_tokens = feed_mod._resolve_team_tokens("LA Clippers")
    assert "lac" in lac_tokens
    assert "los angeles clippers" in lac_tokens
    assert "1610612746" in lac_tokens
    assert feed_mod._resolve_team_tokens("   ") == set()


def test_football_com_parser_resolves_la_clippers_and_logs_unknown(tmp_path, caplog):
    """Verify _parse_football_com_payload parses LA Clippers @ SAS and warns when skipping unknown teams."""
    import logging

    client = NBAClient(cache_dir=str(tmp_path / "cache"))
    payload = {
        "data": {
            "tournaments": [
                {
                    "events": [
                        {
                            "eventId": "sr:match:73719718",
                            "estimateStartTime": 1795136400000,
                            "homeTeamName": "San Antonio Spurs",
                            "awayTeamName": "LA Clippers",
                            "markets": [
                                {
                                    "id": "225",
                                    "specifier": "total=221.5",
                                    "outcomes": [
                                        {"id": "12", "desc": "Over 221.5", "odds": "1.90"},
                                        {"id": "13", "desc": "Under 221.5", "odds": "1.90"},
                                    ],
                                }
                            ],
                        },
                        {
                            "eventId": "sr:match:99999999",
                            "estimateStartTime": 1795136400000,
                            "homeTeamName": "London Lions",
                            "awayTeamName": "San Antonio Spurs",
                            "markets": [],
                        },
                    ]
                }
            ]
        }
    }

    with caplog.at_level(logging.WARNING, logger="nba_toolkit"):
        df = client._parse_football_com_payload(payload)

    assert len(df) == 1
    row = df.iloc[0]
    assert row["event_id"] == "sr:match:73719718"
    assert row["away_tri"] == "LAC"
    assert row["home_tri"] == "SAS"
    assert int(row["away_tid"]) == 1610612746
    assert int(row["home_tid"]) == 1610612759
    assert any("sr:match:99999999" in rec.message and "London Lions" in rec.message for rec in caplog.records)

