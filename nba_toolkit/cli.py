"""Command line interface:  python -m nba_toolkit <command> ...

Examples
--------
  python -m nba_toolkit endpoints
  python -m nba_toolkit describe leaguedashplayerstats
  python -m nba_toolkit get leaguedashplayerstats season=2025-26 per_mode_detailed=PerGame --out data
  python -m nba_toolkit player "Stephen Curry"
  python -m nba_toolkit team lakers
  python -m nba_toolkit live
  python -m nba_toolkit cache stats
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .client import NBAClient
from .errors import NBAToolkitError


def _parse_kv(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"parameter {pair!r} must look like name=value")
        k, v = pair.split("=", 1)
        out[k.strip()] = v
    return out


def _show(df: pd.DataFrame, head: int) -> None:
    with pd.option_context("display.max_columns", 40, "display.width", 220):
        text = df.head(head).to_string() if head else df.to_string()
        try:
            print(text)
        except UnicodeEncodeError:
            print(text.encode("ascii", errors="replace").decode("ascii"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nba_toolkit", description="Rate-limited, cached access to every NBA.com stats endpoint")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    ap.add_argument("--cache-mode", choices=["default", "refresh", "off", "offline"])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("endpoints", help="list endpoints")
    p.add_argument("--kind", choices=["all", "stats", "live"], default="all")

    p = sub.add_parser("describe", help="parameters, defaults, choices and datasets of an endpoint")
    p.add_argument("name")

    p = sub.add_parser("get", help="call any endpoint: get NAME key=value ...")
    p.add_argument("name")
    p.add_argument("params", nargs="*")
    p.add_argument("--dataset", help="only show this dataset")
    p.add_argument("--head", type=int, default=10, help="rows to print per dataset (0 = all)")
    p.add_argument("--out", help="directory to save datasets into")
    p.add_argument("--format", default="csv", choices=["csv", "json", "xlsx"])

    p = sub.add_parser("player", help="find a player and show info + career")
    p.add_argument("query")

    p = sub.add_parser("team", help="find a team and show roster")
    p.add_argument("query")
    p.add_argument("--season")

    p = sub.add_parser("live", help="today's live scoreboard with localized start times")
    p.add_argument("--tz", default="WAT", help="timezone for game start times (default: WAT)")
    p.add_argument("--head", type=int, default=15, help="rows to display (0 = all)")
    p.add_argument("--out", help="save DataFrame to file (csv/json)")

    p = sub.add_parser("schedule", help="NBA game schedule and upcoming matchups with start times in WAT")
    p.add_argument("--season", help="NBA season (e.g. 2025/2026, 2026-27)")
    p.add_argument("--team", help="filter by team (e.g. Lakers, GSW, BOS)")
    p.add_argument("--upcoming", action="store_true", help="only show upcoming/future games")
    p.add_argument("--days", type=int, help="limit to games occurring within next N days (e.g. 7)")
    p.add_argument("--tz", default="WAT", help="timezone for game start times (default: WAT)")
    p.add_argument("--head", type=int, default=20, help="rows to display (0 = all)")
    p.add_argument("--out", help="save DataFrame to file (csv/json)")

    p = sub.add_parser("cache", help="cache maintenance")
    p.add_argument("action", choices=["stats", "clear", "purge-expired"])

    p = sub.add_parser("pbp", help="pbpstats possession & lineup analytics")
    p.add_argument("type", choices=["possessions", "lineups", "shots", "events"])
    p.add_argument("game_id", help="10-digit NBA game ID (e.g. 0042300401)")
    p.add_argument("--no-garbage", action="store_true", help="filter out garbage time blowouts")
    p.add_argument("--head", type=int, default=15, help="rows to display (0 = all)")
    p.add_argument("--out", help="save DataFrame to file (csv/json)")

    p = sub.add_parser("injuries", help="live NBA injury report")
    p.add_argument("--team", help="filter by team (e.g. Lakers, GSW, BOS)")
    p.add_argument("--head", type=int, default=25, help="rows to display (0 = all)")
    p.add_argument("--out", help="save DataFrame to file (csv/json)")

    p = sub.add_parser("news", help="breaking NBA news and team updates")
    p.add_argument("--team", help="filter by team (e.g. Lakers, Knicks, GSW)")
    p.add_argument("--limit", type=int, default=15, help="max articles to retrieve")
    p.add_argument("--out", help="save DataFrame to file (csv/json)")

    p = sub.add_parser("lineups", help="confirmed official or projected starting lineups with minute projections")
    p.add_argument("--team", help="team name or abbreviation (e.g. Lakers, GSW, BOS)")
    p.add_argument("--game", help="10-digit NBA game ID (e.g. 0022600099)")
    p.add_argument("--no-minutes", action="store_true", help="disable minute projection calculation")
    p.add_argument("--head", type=int, default=20, help="rows to display (0 = all)")
    p.add_argument("--out", help="save DataFrame to file (csv/json)")

    p = sub.add_parser("depth", help="team depth chart by position with injury status")
    p.add_argument("team", help="team name or abbreviation (e.g. Lakers, GSW, Bucks)")
    p.add_argument("--head", type=int, default=30, help="rows to display (0 = all)")
    p.add_argument("--out", help="save DataFrame to file (csv/json)")

    p = sub.add_parser("oncourt", help="currently active 5-man units on court during live game")
    p.add_argument("--game", help="10-digit NBA game ID")
    p.add_argument("--team", help="filter by team (e.g. LAL, GSW)")
    p.add_argument("--out", help="save DataFrame to file (csv/json)")

    p = sub.add_parser("tracking", help="modern optical player tracking (rebounding, passing, drives, etc.)")
    p.add_argument("--player", required=True, help="player name or ID (e.g. 'LeBron James', 'Curry', 2544)")
    p.add_argument("--measure", default="rebounding", help="tracking measure (rebounding, passing, drives, possessions, defense, catchshoot, etc.)")
    p.add_argument("--season", help="NBA season (e.g. 2024-25)")
    p.add_argument("--totals", action="store_true", help="totals mode instead of per-game")
    p.add_argument("--head", type=int, default=20, help="rows to display (0 = all)")
    p.add_argument("--out", help="save DataFrame to file (csv/json)")

    args = ap.parse_args(argv)
    logging.basicConfig(
        level=[logging.WARNING, logging.INFO, logging.DEBUG][min(args.verbose, 2)],
        format="%(levelname)s %(name)s: %(message)s",
    )
    overrides = {"cache_mode": args.cache_mode} if args.cache_mode else {}
    nba = NBAClient(**overrides)

    try:
        if args.cmd == "endpoints":
            names = nba.endpoints(args.kind)
            for n in names:
                print(n)
            print(f"\n{len(names)} endpoints", file=sys.stderr)
        elif args.cmd == "describe":
            print(json.dumps(nba.describe(args.name), indent=2, default=str))
        elif args.cmd == "get":
            res = nba.get(args.name, **_parse_kv(args.params))
            print(f"# {res.url}  ({'cache' if res.from_cache else 'network'}, {res.elapsed_s:.2f}s)")
            for name, df in res:
                if args.dataset and name != args.dataset:
                    continue
                print(f"\n== {name}: {df.shape[0]} rows x {df.shape[1]} cols")
                _show(df, args.head)
            if args.out:
                for path in res.save(args.out, args.format):
                    print("saved", path)
        elif args.cmd == "player":
            print(nba.find_players(args.query, limit=5).to_string(index=False))
            info = nba.player_info(args.query)
            print()
            _show(info["CommonPlayerInfo"].T, 0)
            print("\nCareer (per game):")
            _show(nba.player_career(args.query)["SeasonTotalsRegularSeason"], 0)
        elif args.cmd == "team":
            tid = nba.team_id(args.query)
            roster = nba.team_roster(tid, season=args.season)
            _show(roster["CommonTeamRoster"], 0)
        elif args.cmd == "live":
            games = nba.live_scoreboard(tz=args.tz)
            time_col = f"time_{args.tz.lower()}"
            cols = [c for c in ["gameId", time_col, "gameStatusText", "awayTeam_teamTricode", "awayTeam_score",
                                "homeTeam_score", "homeTeam_teamTricode"] if c in games]
            _show(games[cols] if cols else games, args.head)
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.suffix.lower() == ".json":
                    games.to_json(out_path, orient="records", indent=2)
                else:
                    games.to_csv(out_path, index=False)
                print(f"saved to {out_path}")
        elif args.cmd == "schedule":
            df = nba.schedule(
                season=args.season,
                team=args.team,
                upcoming_only=args.upcoming or (args.days is not None),
                days=args.days,
                tz=args.tz,
            )
            target = f" for {args.team}" if args.team else ""
            timing = f" (Next {args.days} Days)" if args.days else (" (Upcoming)" if args.upcoming else "")
            print(f"== NBA Game Schedule{target}{timing} in {args.tz.upper()}: {len(df)} games")
            time_col = f"time_{args.tz.lower()}"
            date_col = f"date_{args.tz.lower()}"
            cols = [c for c in ["game_id", date_col, time_col, "matchup", "status", "arena", "city"] if c in df.columns]
            _show(df[cols] if cols else df, args.head)
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.suffix.lower() == ".json":
                    df.to_json(out_path, orient="records", indent=2)
                else:
                    df.to_csv(out_path, index=False)
                print(f"saved to {out_path}")
        elif args.cmd == "cache":
            cache = nba.session.cache
            if cache is None:
                print("cache disabled")
            elif args.action == "stats":
                print(json.dumps(cache.stats(), indent=2))
            elif args.action == "clear":
                print(f"removed {cache.clear()} entries")
            else:
                print(f"removed {cache.purge_expired()} expired entries")
        elif args.cmd == "pbp":
            pbp_game = nba.pbp_game(args.game_id)
            if args.type == "possessions":
                df = pbp_game.possessions(filter_garbage=args.no_garbage)
            elif args.type == "lineups":
                df = pbp_game.lineup_stints(filter_garbage=args.no_garbage)
            elif args.type == "shots":
                df = pbp_game.shots(filter_garbage=args.no_garbage)
            else:
                df = pbp_game.events(filter_garbage=args.no_garbage)

            print(f"== pbpstats {args.type} for game {args.game_id}: {df.shape[0]} rows x {df.shape[1]} cols")
            if args.no_garbage:
                print("   (garbage-time blowouts filtered)")
            _show(df, args.head)

            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.suffix.lower() == ".json":
                    df.to_json(out_path, orient="records", indent=2)
                else:
                    df.to_csv(out_path, index=False)
                print(f"saved to {out_path}")
        elif args.cmd == "injuries":
            df = nba.injuries(team=args.team)
            target = f" for {args.team}" if args.team else " across all teams"
            print(f"== NBA Injury Report{target}: {len(df)} players")
            cols = [c for c in ["team", "player", "position", "status", "detail", "return_date", "comment"] if c in df.columns]
            _show(df[cols] if cols else df, args.head)
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.suffix.lower() == ".json":
                    df.to_json(out_path, orient="records", indent=2)
                else:
                    df.to_csv(out_path, index=False)
                print(f"saved to {out_path}")
        elif args.cmd == "news":
            df = nba.news(team=args.team, limit=args.limit)
            target = f" for {args.team}" if args.team else " (league-wide)"
            print(f"== NBA News{target}: {len(df)} articles")
            cols = [c for c in ["headline", "published", "byline", "categories", "link"] if c in df.columns]
            _show(df[cols] if cols else df, 0)
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.suffix.lower() == ".json":
                    df.to_json(out_path, orient="records", indent=2)
                else:
                    df.to_csv(out_path, index=False)
                print(f"saved to {out_path}")
        elif args.cmd == "lineups":
            df = nba.lineups(team=args.team, game_id=args.game, include_minutes=not args.no_minutes)
            target = f" for {args.team}" if args.team else (f" for game {args.game}" if args.game else "")
            status_summary = f" [{df['status'].iloc[0]}]" if not df.empty and "status" in df.columns else ""
            print(f"== NBA Starting Lineups{target}{status_summary}: {len(df)} players")
            cols = [
                c for c in [
                    "team", "position", "player", "status", "projected_min",
                    "starter_mpg", "last10_mpg", "injury_status", "notes"
                ] if c in df.columns
            ]
            _show(df[cols] if cols else df, args.head)
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.suffix.lower() == ".json":
                    df.to_json(out_path, orient="records", indent=2)
                else:
                    df.to_csv(out_path, index=False)
                print(f"saved to {out_path}")
        elif args.cmd == "depth":
            df = nba.depth_chart(team=args.team)
            team_title = df["team"].iloc[0] if not df.empty and "team" in df.columns else args.team
            print(f"== Depth Chart for {team_title}: {len(df)} players")
            cols = [c for c in ["position", "depth_rank", "player", "injury_status", "injury_detail"] if c in df.columns]
            _show(df[cols] if cols else df, args.head)
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.suffix.lower() == ".json":
                    df.to_json(out_path, orient="records", indent=2)
                else:
                    df.to_csv(out_path, index=False)
                print(f"saved to {out_path}")
        elif args.cmd == "oncourt":
            df = nba.on_court(game_id=args.game, team=args.team)
            print(f"== Active On-Court Units: {len(df)} players on floor")
            cols = [c for c in ["team", "player", "position", "jersey", "points", "fouls", "plus_minus"] if c in df.columns]
            _show(df[cols] if cols else df, 0)
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.suffix.lower() == ".json":
                    df.to_json(out_path, orient="records", indent=2)
                else:
                    df.to_csv(out_path, index=False)
                print(f"saved to {out_path}")
        elif args.cmd == "tracking":
            per_mode = "Totals" if args.totals else "PerGame"
            df = nba.player_tracking(player=args.player, measure=args.measure, season=args.season, per_mode=per_mode)
            print(f"== Modern Optical Player Tracking ({args.measure.title()}) for {args.player}: {len(df)} row(s)")
            _show(df, args.head)
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                if out_path.suffix.lower() == ".json":
                    df.to_json(out_path, orient="records", indent=2)
                else:
                    df.to_csv(out_path, index=False)
                print(f"saved to {out_path}")
    except (NBAToolkitError, KeyError, TypeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        if args.verbose:
            print(json.dumps(nba.stats(), indent=2, default=str), file=sys.stderr)
        nba.close()
    return 0
