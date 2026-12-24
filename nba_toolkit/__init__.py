"""nba_toolkit - production-grade access to every nba_api endpoint.

Quick start::

    from nba_toolkit import NBAClient
    nba = NBAClient()                       # installs the smart transport into nba_api
    nba.league_player_stats("2025-26").head()
    nba.get("playerdashptshots", player_id=2544, team_id=1610612747).names
"""

from .cache import ResponseCache, ttl_for
from .client import EndpointResult, NBAClient, current_season, normalize_season, previous_season, season_string
from .config import Config, HostPolicy
from .errors import (
    CircuitOpenError,
    NBABlockedError,
    NBAEndpointUnavailable,
    NBARequestError,
    NBAToolkitError,
    NBAUnavailableError,
    OfflineCacheMiss,
)
from .feed import fetch_injuries, fetch_news
from .lineups import fetch_depth_chart, fetch_lineups, fetch_on_court
from .minutes import MinutesProjector
from .pbp import PBPGame, clock_to_seconds, is_garbage_time, load_pbp_game
from .schedule import fetch_schedule, resolve_timezone
from .tracking import TRACKING_MEASURES, fetch_player_tracking
from .transport import SmartSession

__all__ = [
    "NBAClient", "EndpointResult", "Config", "HostPolicy", "SmartSession", "ResponseCache", "ttl_for",
    "PBPGame", "load_pbp_game", "clock_to_seconds", "is_garbage_time",
    "fetch_injuries", "fetch_news",
    "fetch_depth_chart", "fetch_lineups", "fetch_on_court", "MinutesProjector",
    "fetch_player_tracking", "TRACKING_MEASURES",
    "fetch_schedule", "resolve_timezone",
    "current_season", "previous_season", "season_string", "normalize_season",
    "NBAToolkitError", "NBARequestError", "NBAUnavailableError", "NBAEndpointUnavailable",
    "NBABlockedError", "CircuitOpenError", "OfflineCacheMiss",
]
__version__ = "1.8.0"
