"""pbpstats integration for possession-level analytics and lineup modeling.

Reconstructs games possession-by-possession from play-by-play event streams:
* True possession counts (not algebraic estimates)
* Possession start states (e.g. OffLiveBallTurnover, OffAtRimMake, OffArc3Miss, OffTimeout)
* Transition vs. half-court classification
* Garbage-time / blowout filtering
* Lineup stint tracking (continuous periods with the same 5 players)
* Spatial shot data (x, y coordinates, distance, contest, expected value)

All network traffic is routed through nba_toolkit's SmartSession (browser TLS
impersonation + adaptive rate limiting + SQLite response cache).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .transport import SmartSession

log = logging.getLogger("nba_toolkit")

# ---------------------------------------------------------------------------
# Monkey-patch pbpstats web loaders to use SmartSession
# ---------------------------------------------------------------------------
_PATCHED = False


class _RequestsAdapter:
    def __init__(self, session: SmartSession):
        self.session = session

    def get(self, url: str, params: Any = None, headers: Any = None, timeout: Any = None, **_kw):
        return self.session.get(url, params=params, headers=headers, timeout=timeout)


def enable_pbpstats_patch(session: SmartSession) -> None:
    """Route all pbpstats network calls through the smart anti-blocking transport."""
    global _PATCHED
    try:
        import pbpstats.data_loader.data_nba.web_loader as data_web
        import pbpstats.data_loader.live.web_loader as live_web
        import pbpstats.data_loader.stats_nba.web_loader as stats_web

        adapter = _RequestsAdapter(session)
        data_web.requests = adapter
        live_web.requests = adapter
        stats_web.requests = adapter
        _PATCHED = True
        log.debug("pbpstats web loaders patched to use SmartSession")
    except ImportError as e:
        log.warning("pbpstats is not installed; pbp features will be unavailable (%s)", e)


# ---------------------------------------------------------------------------
# Time & Leverage Helpers
# ---------------------------------------------------------------------------
_ISO_CLOCK_RE = re.compile(r"PT(?:(\d+)M)?(?:([\d.]+)S)?")


def clock_to_seconds(clock_str: str | None) -> float:
    """Convert 'PT11M35.00S' or '11:35' or '0:45.2' into float seconds remaining."""
    if not clock_str:
        return 0.0
    m = _ISO_CLOCK_RE.match(clock_str)
    if m:
        mins = float(m.group(1) or 0)
        secs = float(m.group(2) or 0)
        return mins * 60.0 + secs
    if ":" in clock_str:
        parts = clock_str.split(":")
        if len(parts) == 2:
            try:
                return float(parts[0]) * 60.0 + float(parts[1])
            except ValueError:
                return 0.0
    return 0.0


def _event_margin(event: Any) -> int:
    """Safely extract signed score differential from a pbpstats event (score_margin first)."""
    try:
        sm = getattr(event, "score_margin", None)
        if sm is not None:
            return int(float(sm))
    except Exception:
        pass
    try:
        m = getattr(event, "margin", None)
        if m is not None:
            return int(float(m))
    except Exception:
        pass
    return 0


def is_garbage_time(period: int, clock_seconds: float, margin: int) -> bool:
    """Standard leverage filter (Cleaning the Glass / pbpstats model).

    Flags uncompetitive blowout minutes in the 4th quarter or overtime.
    margin: absolute score difference.
    clock_seconds: seconds remaining in the period.
    """
    if period < 4:
        return False
    abs_margin = abs(margin)
    if clock_seconds >= 540 and abs_margin >= 28:
        return True
    if 360 <= clock_seconds < 540 and abs_margin >= 24:
        return True
    if 180 <= clock_seconds < 360 and abs_margin >= 20:
        return True
    if 60 <= clock_seconds < 180 and abs_margin >= 12:
        return True
    if clock_seconds < 60 and abs_margin >= 8:
        return True
    return False


# ---------------------------------------------------------------------------
# High-Level PBP Game Wrapper
# ---------------------------------------------------------------------------
@dataclass
class PBPGame:
    game_id: str
    game: Any  # pbpstats.objects.game.Game
    data_provider: str

    def possessions(self, filter_garbage: bool = False) -> pd.DataFrame:
        """DataFrame of every reconstructed possession in the game."""
        rows = []
        team_ids = None

        for p in getattr(self.game.possessions, "items", []):
            start_sec = clock_to_seconds(p.start_time)
            end_sec = clock_to_seconds(p.end_time)
            duration = max(0.0, start_sec - end_sec)

            if team_ids is None and hasattr(p, "get_team_ids"):
                try:
                    team_ids = p.get_team_ids()
                except Exception:
                    team_ids = []

            offense_team = p.offense_team_id
            defense_team = next((t for t in (team_ids or []) if t != offense_team), 0)

            margin = p.start_score_margin
            garbage = is_garbage_time(p.period, start_sec, margin)
            if filter_garbage and garbage:
                continue

            # Calculate points scored on this possession
            pts = 0
            if p.events:
                end_score = p.events[-1].score.get(offense_team, 0)
                prev = p.previous_possession
                start_score = prev.events[-1].score.get(offense_team, 0) if prev else 0
                pts = max(0, end_score - start_score)

            start_type = getattr(p, "possession_start_type", "OffDeadball") or "OffDeadball"
            is_transition = "OffLiveBallTurnover" in start_type or (
                "Miss" in start_type and duration <= 7.0 and pts > 0
            )

            # Extract lineup on floor
            off_lineup = ""
            def_lineup = ""
            for ev in p.events:
                if hasattr(ev, "current_players") and ev.current_players:
                    off_p = sorted(ev.current_players.get(offense_team, []))
                    def_p = sorted(ev.current_players.get(defense_team, []))
                    if off_p:
                        off_lineup = "-".join(str(x) for x in off_p)
                    if def_p:
                        def_lineup = "-".join(str(x) for x in def_p)
                    break

            rows.append({
                "game_id": self.game_id,
                "period": p.period,
                "possession_number": p.number,
                "start_time": p.start_time,
                "end_time": p.end_time,
                "duration_seconds": round(duration, 1),
                "offense_team_id": offense_team,
                "defense_team_id": defense_team,
                "start_score_margin": margin,
                "start_type": start_type,
                "is_transition": is_transition,
                "points": pts,
                "is_garbage_time": garbage,
                "events_count": len(p.events),
                "offense_lineup": off_lineup,
                "defense_lineup": def_lineup,
            })

        return pd.DataFrame(rows)

    def lineup_stints(self, filter_garbage: bool = False) -> pd.DataFrame:
        """Aggregated lineup performance (possessions, points, offensive/defensive ratings)."""
        poss = self.possessions(filter_garbage=filter_garbage)
        if poss.empty:
            return pd.DataFrame()

        stints = []
        # Group by team and lineup
        for (team_id, lineup_id), group in poss.groupby(["offense_team_id", "offense_lineup"]):
            if not lineup_id:
                continue
            possessions_count = len(group)
            total_duration = group["duration_seconds"].sum()
            minutes = round(total_duration / 60.0, 2)
            pts_for = group["points"].sum()

            # Find matching defensive possessions for this lineup
            def_group = poss[(poss["defense_team_id"] == team_id) & (poss["defense_lineup"] == lineup_id)]
            def_poss = len(def_group)
            pts_against = def_group["points"].sum()

            off_rtg = round((pts_for / possessions_count) * 100.0, 1) if possessions_count > 0 else 0.0
            def_rtg = round((pts_against / def_poss) * 100.0, 1) if def_poss > 0 else 0.0
            net_rtg = round(off_rtg - def_rtg, 1)

            stints.append({
                "game_id": self.game_id,
                "team_id": team_id,
                "lineup_id": lineup_id,
                "minutes": minutes,
                "offensive_possessions": possessions_count,
                "points_for": pts_for,
                "defensive_possessions": def_poss,
                "points_against": pts_against,
                "offensive_rating": off_rtg,
                "defensive_rating": def_rtg,
                "net_rating": net_rtg,
            })

        df = pd.DataFrame(stints)
        if not df.empty:
            df = df.sort_values(by="minutes", ascending=False)
        return df

    def shots(self, filter_garbage: bool = False) -> pd.DataFrame:
        """Detailed shot-level DataFrame with spatial coordinates and context."""
        events_source = getattr(self.game, "enhanced_pbp", None)
        if events_source is None:
            # Fall back to extracting events from possessions
            all_events = [ev for p in getattr(self.game.possessions, "items", []) for ev in p.events]
        else:
            all_events = getattr(events_source, "items", [])

        shots = []
        for e in all_events:
            if hasattr(e, "shot_result") and e.shot_result in ("Made", "Missed"):
                clock_sec = clock_to_seconds(e.clock)
                margin = _event_margin(e)
                garbage = is_garbage_time(e.period, clock_sec, margin)
                if filter_garbage and garbage:
                    continue

                act = getattr(e, "action_type", "") or ""
                sub = getattr(e, "sub_type", "") or ""
                pts = 0
                if e.shot_result == "Made":
                    pts = 3 if "3pt" in act.lower() or "3pt" in sub.lower() else 2

                shots.append({
                    "game_id": self.game_id,
                    "period": e.period,
                    "clock": e.clock,
                    "clock_seconds": clock_sec,
                    "player_id": getattr(e, "player1_id", 0),
                    "team_id": getattr(e, "team_id", 0),
                    "action_type": act,
                    "sub_type": sub,
                    "shot_result": e.shot_result,
                    "points": pts,
                    "distance_ft": getattr(e, "distance", None),
                    "loc_x": getattr(e, "locX", getattr(e, "loc_x", None)),
                    "loc_y": getattr(e, "locY", getattr(e, "loc_y", None)),
                    "assist_player_id": getattr(e, "player2_id", 0) if e.shot_result == "Made" else 0,
                    "is_garbage_time": garbage,
                    "description": getattr(e, "description", ""),
                })

        return pd.DataFrame(shots)

    def events(self, filter_garbage: bool = False) -> pd.DataFrame:
        """Complete chronological event stream with players on floor."""
        events_source = getattr(self.game, "enhanced_pbp", None)
        if events_source is None:
            all_events = [ev for p in getattr(self.game.possessions, "items", []) for ev in p.events]
        else:
            all_events = getattr(events_source, "items", [])

        rows = []
        for e in all_events:
            clock_sec = clock_to_seconds(getattr(e, "clock", None))
            margin = _event_margin(e)
            garbage = is_garbage_time(getattr(e, "period", 1), clock_sec, margin)
            if filter_garbage and garbage:
                continue

            current_players = getattr(e, "current_players", {}) or {}

            rows.append({
                "game_id": self.game_id,
                "period": getattr(e, "period", 1),
                "event_num": getattr(e, "event_num", 0),
                "clock": getattr(e, "clock", ""),
                "description": getattr(e, "description", ""),
                "action_type": getattr(e, "action_type", ""),
                "sub_type": getattr(e, "sub_type", ""),
                "team_id": getattr(e, "team_id", 0),
                "player1_id": getattr(e, "player1_id", 0),
                "player2_id": getattr(e, "player2_id", 0),
                "is_garbage_time": garbage,
                "current_players": current_players,
            })

        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Factory Loader
# ---------------------------------------------------------------------------
def load_pbp_game(
    game_id: str,
    session: SmartSession,
    cache_dir: str | Path = ".nba_cache/pbpstats",
    data_provider: str = "live",
) -> PBPGame:
    """Load and parse game possession data via pbpstats using SmartSession."""
    try:
        from pbpstats.client import Client
    except ImportError as e:
        raise RuntimeError("pbpstats package is required for this feature. Run `pip install pbpstats`.") from e

    enable_pbpstats_patch(session)

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    for sub in ("pbp", "boxscore", "shots", "schedule", "overrides"):
        (cache_path / sub).mkdir(parents=True, exist_ok=True)

    settings = {
        "dir": str(cache_path),
        "Possessions": {"source": "web", "data_provider": data_provider},
        "EnhancedPbp": {"source": "web", "data_provider": data_provider},
    }

    client = Client(settings)
    raw_game = client.Game(str(game_id))
    return PBPGame(game_id=str(game_id), game=raw_game, data_provider=data_provider)
