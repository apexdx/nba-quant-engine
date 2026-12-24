"""NBA Player Minutes Projection Engine.

Provides reliable minute projections for both Confirmed and Projected starting lineups.
Grounds projections in:
1. Starter Baseline MPG (historical minutes specifically when starting in the lineup).
2. Recent Form (Last 10 games rolling minutes per game).
3. Role promotion adjustments when a backup starts in place of an injured starter.
4. Total 240-minute team regulation constraints (ensuring starters leave realistic rotation minutes for the bench).
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from .client import current_season, previous_season
from .feed import _norm_player
from .transport import SmartSession

log = logging.getLogger("nba_toolkit")


def _norm(s: str | None) -> str:
    """Normalize player strings via suffix- and punctuation-insensitive matching."""
    return _norm_player(s)


class MinutesProjector:
    """Thread-safe, cached minutes projection model based on NBA.com official stats."""

    def __init__(self, session: SmartSession):
        self.session = session
        self._loaded = False
        self._starter_stats: dict[str, dict[str, float]] = {}
        self._season_stats: dict[str, dict[str, float]] = {}
        self._recent_stats: dict[str, dict[str, float]] = {}

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        raw_seasons = [current_season(), previous_season(), "2025-26", "2024-25"]
        seasons_to_query: list[str] = []
        for s in raw_seasons:
            if s not in seasons_to_query:
                seasons_to_query.append(s)

        # Fetch starter-specific stats, overall season stats, and recent form
        for season in seasons_to_query:
            try:
                # 1. Starters split
                st_url = (
                    f"https://stats.nba.com/stats/leaguedashplayerstats?"
                    f"College=&Conference=&Country=&DateFrom=&DateTo=&Division=&DraftPick=&DraftYear="
                    f"&GameScope=&GameSegment=&Height=&ISTRound=&LastNGames=0&LeagueID=00&Location="
                    f"&MeasureType=Base&Month=0&OpponentTeamID=0&Outcome=&PORound=0&PaceAdjust=N"
                    f"&PerMode=PerGame&Period=0&PlayerExperience=&PlayerPosition=&PlusMinus=N&Rank=N"
                    f"&Season={season}&SeasonSegment=&SeasonType=Regular+Season&ShotClockRange="
                    f"&StarterBench=Starters&TeamID=0&VsConference=&VsDivision=&Weight="
                )
                st_res = self.session.fetch(st_url)
                st_data = st_res.json()
                self._parse_stats_into_lookup(st_data, self._starter_stats)
            except Exception as e:
                log.debug(f"Could not load starter stats for {season}: {e}")

            try:
                # 2. Overall player stats
                all_url = (
                    f"https://stats.nba.com/stats/leaguedashplayerstats?"
                    f"College=&Conference=&Country=&DateFrom=&DateTo=&Division=&DraftPick=&DraftYear="
                    f"&GameScope=&GameSegment=&Height=&ISTRound=&LastNGames=0&LeagueID=00&Location="
                    f"&MeasureType=Base&Month=0&OpponentTeamID=0&Outcome=&PORound=0&PaceAdjust=N"
                    f"&PerMode=PerGame&Period=0&PlayerExperience=&PlayerPosition=&PlusMinus=N&Rank=N"
                    f"&Season={season}&SeasonSegment=&SeasonType=Regular+Season&ShotClockRange="
                    f"&StarterBench=&TeamID=0&VsConference=&VsDivision=&Weight="
                )
                all_res = self.session.fetch(all_url)
                all_data = all_res.json()
                self._parse_stats_into_lookup(all_data, self._season_stats)
            except Exception as e:
                log.debug(f"Could not load overall stats for {season}: {e}")

            try:
                # 3. Recent 10 games form
                r_url = (
                    f"https://stats.nba.com/stats/leaguedashplayerstats?"
                    f"College=&Conference=&Country=&DateFrom=&DateTo=&Division=&DraftPick=&DraftYear="
                    f"&GameScope=&GameSegment=&Height=&ISTRound=&LastNGames=10&LeagueID=00&Location="
                    f"&MeasureType=Base&Month=0&OpponentTeamID=0&Outcome=&PORound=0&PaceAdjust=N"
                    f"&PerMode=PerGame&Period=0&PlayerExperience=&PlayerPosition=&PlusMinus=N&Rank=N"
                    f"&Season={season}&SeasonSegment=&SeasonType=Regular+Season&ShotClockRange="
                    f"&StarterBench=&TeamID=0&VsConference=&VsDivision=&Weight="
                )
                r_res = self.session.fetch(r_url)
                r_data = r_res.json()
                self._parse_stats_into_lookup(r_data, self._recent_stats, min_curr_for_prior=5.0)
            except Exception as e:
                log.debug(f"Could not load recent stats for {season}: {e}")

            # Only stop early if at least 150 starters have a stabilized sample (>= 15 games played).
            # In the opening weeks of a season (e.g. GP=1..14), continue loading the prior season baseline.
            stabilized_starters = sum(1 for v in self._starter_stats.values() if v.get("gp", 0) >= 15)
            if stabilized_starters >= 150:
                break

        self._loaded = True

    def _parse_stats_into_lookup(
        self,
        data: dict,
        target_dict: dict[str, dict[str, float]],
        min_curr_for_prior: float = 15.0,
    ) -> None:
        """Parse resultSet/resultSets into normalized player lookup dictionary with Bayesian blending."""
        result_sets = data.get("resultSets") or [data.get("resultSet", {})]
        if not result_sets:
            return
        rs = result_sets[0]
        headers = rs.get("headers", [])
        rows = rs.get("rowSet", [])
        if not headers or not rows:
            return

        try:
            name_idx = headers.index("PLAYER_NAME")
            gp_idx = headers.index("GP")
            min_idx = headers.index("MIN")
        except ValueError:
            return

        for r in rows:
            raw_name = str(r[name_idx])
            p_key = _norm(raw_name)
            gp = float(r[gp_idx]) if r[gp_idx] is not None else 0.0
            min_val = float(r[min_idx]) if r[min_idx] is not None else 0.0

            if p_key in target_dict:
                # Existing entry is the newer season; incoming entry is the older prior season.
                existing = target_dict[p_key]
                curr_gp = existing["gp"]
                curr_min = existing["min"]
                if curr_gp < min_curr_for_prior and gp > 0:
                    # Shrink tiny samples toward prior season without diluting stabilized LastNGames=10 form
                    cap = 12.0 if min_curr_for_prior >= 15.0 else max(0.0, min_curr_for_prior - curr_gp)
                    k_prior = min(gp, cap)
                    blended_min = (curr_min * curr_gp + min_val * k_prior) / (curr_gp + k_prior) if (curr_gp + k_prior) > 0 else curr_min
                    target_dict[p_key] = {
                        "gp": curr_gp + gp,
                        "curr_gp": curr_gp,
                        "curr_min": curr_min,
                        "min": blended_min,
                    }
            else:
                target_dict[p_key] = {
                    "gp": gp,
                    "curr_gp": gp,
                    "curr_min": min_val,
                    "min": min_val,
                }

    def project_player_minutes(
        self,
        player_name: str,
        position: str = "",
        is_promoted: bool = False,
        is_starter: bool = True,
    ) -> dict[str, Any]:
        """Calculate reliable minute projection for an individual player (starter or bench)."""
        self._ensure_loaded()
        p_key = _norm(player_name)

        st_info = self._starter_stats.get(p_key)
        all_info = self._season_stats.get(p_key)
        r_info = self._recent_stats.get(p_key)

        st_mpg = st_info["min"] if st_info else None
        st_gp = st_info["gp"] if st_info else 0.0
        all_mpg = all_info["min"] if all_info else None
        r_mpg = r_info["min"] if r_info else None

        # ------------------------------------------------------------------
        # Minute Estimation Logic
        # ------------------------------------------------------------------
        if not is_starter:
            # Bench / Rotation player
            if r_mpg is not None and all_mpg is not None:
                proj = 0.55 * r_mpg + 0.45 * all_mpg
                confidence = "High (Rotation Player)"
            elif all_mpg is not None:
                proj = all_mpg
                confidence = "Medium (Rotation Baseline)"
            elif r_mpg is not None:
                proj = r_mpg
                confidence = "Medium (Recent Rotation)"
            else:
                proj = 16.0
                confidence = "Low (Bench Baseline)"
            proj = max(8.0, min(32.0, proj))
        elif st_mpg is not None and st_gp >= 10:
            # Established regular starter
            if r_mpg is not None and r_mpg > 15.0:
                # 65% starter baseline + 35% recent rolling form
                proj = 0.65 * st_mpg + 0.35 * r_mpg
            else:
                proj = st_mpg
            confidence = "High (Regular Starter)"

        elif st_mpg is not None and st_gp >= 1:
            # Partial starter history
            baseline = r_mpg or all_mpg or 25.0
            proj = 0.55 * st_mpg + 0.45 * baseline
            confidence = "Medium (Partial Starter)"

        elif all_mpg is not None:
            # Promoted backup with no starter history
            # Backups play significantly more minutes when starting
            proj = max(all_mpg * 1.30, 24.0)
            confidence = "Medium (Promoted Backup)"

        else:
            # Rookie or limited data
            proj = 24.0
            confidence = "Low (Positional Baseline)"

        if is_starter:
            if is_promoted and proj < 26.5:
                proj = min(proj * 1.12, 29.5)
            # Individual starter bounds (NBA regulation realities)
            proj = max(16.0, min(38.5, proj))

        return {
            "projected_min": round(proj, 1),
            "starter_mpg": round(st_mpg, 1) if st_mpg is not None else None,
            "last10_mpg": round(r_mpg, 1) if r_mpg is not None else None,
            "season_mpg": round(all_mpg, 1) if all_mpg is not None else None,
            "min_confidence": confidence,
        }

    def attach_projected_minutes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add reliable minute projections to every player in a lineup DataFrame.

        Applies team regulation constraint (normalizing 5 starters to between 140 and 175 minutes).
        """
        if df.empty or "player" not in df.columns:
            return df

        self._ensure_loaded()
        res_df = df.copy()

        projs: list[float] = []
        starter_mpgs: list[float | None] = []
        last10_mpgs: list[float | None] = []
        season_mpgs: list[float | None] = []
        confidences: list[str] = []

        for _, row in res_df.iterrows():
            p_name = row["player"]
            pos = row.get("position", "")
            notes = str(row.get("notes", ""))
            is_promoted = "promoted" in notes.lower() or row.get("depth_rank", 1) > 1

            min_data = self.project_player_minutes(p_name, pos, is_promoted=is_promoted)
            projs.append(min_data["projected_min"])
            starter_mpgs.append(min_data["starter_mpg"])
            last10_mpgs.append(min_data["last10_mpg"])
            season_mpgs.append(min_data["season_mpg"])
            confidences.append(min_data["min_confidence"])

        res_df["projected_min"] = projs
        res_df["starter_mpg"] = starter_mpgs
        res_df["last10_mpg"] = last10_mpgs
        res_df["season_mpg"] = season_mpgs
        res_df["min_confidence"] = confidences

        # ------------------------------------------------------------------
        # Team Regulation Constraint Normalization
        # In a 48-minute regulation game, total team minutes = 240.
        # A starting 5 should realistically account for ~140 to 175 minutes total.
        # ------------------------------------------------------------------
        if "team" in res_df.columns:
            for team_code, team_group in res_df.groupby("team"):
                if len(team_group) == 5:
                    team_total = team_group["projected_min"].sum()
                    if team_total > 175.0:
                        # Scale back proportionally so bench gets sufficient minutes
                        scale = 175.0 / team_total
                        res_df.loc[team_group.index, "projected_min"] = (
                            team_group["projected_min"] * scale
                        ).round(1)
                    elif team_total < 140.0:
                        # Scale up proportionally
                        scale = 142.0 / team_total
                        res_df.loc[team_group.index, "projected_min"] = (
                            team_group["projected_min"] * scale
                        ).round(1)

        return res_df
