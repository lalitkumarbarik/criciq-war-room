"""
Specialized deterministic tools for the three parallel Cricket Match Intelligence agents.

Each specialist agent receives ONLY its domain-specific tools so tool selection
stays sharp, fast, and free of cross-domain drift.
"""

from __future__ import annotations

import math
from langchain_core.tools import tool

from data.cricket_db import PLAYERS, VENUES, resolve_player, resolve_venue


# =====================================================================
# 1. Pitch, Venue & Weather Analyst Tools
# =====================================================================

@tool
def lookup_venue(venue_name: str) -> str:
    """Look up pitch soil, pace vs spin wicket share, par phase scores, boundaries, and dew profile for a cricket stadium."""
    venue = resolve_venue(venue_name)
    if not venue:
        available = ", ".join(v["name"] for v in VENUES.values())
        return f"Venue '{venue_name}' not found in telemetry DB. Available venues: {available}"
    return (
        f"Venue: {venue['name']} ({venue['city']})\n"
        f"Soil: {venue['soil_type']}\n"
        f"Pitch Profile: {venue['pitch_profile']}\n"
        f"T20 Avg Scores: 1st Inn = {venue['avg_1st_innings_t20']}, 2nd Inn = {venue['avg_2nd_innings_t20']}, "
        f"Chasing Win% = {venue['chasing_win_pct']}%\n"
        f"Wicket Share: Pace {venue['pace_wicket_share_pct']}% vs Spin {venue['spin_wicket_share_pct']}%\n"
        f"T20 Phase Pars: PP (1-6) = {venue['powerplay_par_t20']}, Middle (7-15) = {venue['middle_par_t20']}, "
        f"Death (16-20) = {venue['death_par_t20']}\n"
        f"Boundaries: Straight {venue['boundary_straight_m']}m | Square {venue['boundary_square_m']}m\n"
        f"Dew Likelihood: {venue['dew_likelihood']}\n"
        f"Tactical Notes: {venue['tactical_notes']}"
    )


@tool
def dew_par(venue_name: str, dew_level: str, format_type: str = "T20") -> str:
    """Adjust chasing par score and pace/spin effectiveness based on venue and evening dew level ('Low', 'Moderate', 'High')."""
    venue = resolve_venue(venue_name)
    base_1st = venue["avg_1st_innings_t20"] if venue else 178
    base_chase_win = venue["chasing_win_pct"] if venue else 52
    spin_share = venue["spin_wicket_share_pct"] if venue else 38

    dew = dew_level.lower().strip()
    if "high" in dew:
        par_shift = +14 if format_type.upper() == "T20" else +24
        chase_boost = +11
        spin_penalty = "Severe (-20% grip/turn for finger & wrist spin; yorkers harder to land cleanly)"
    elif "mod" in dew:
        par_shift = +6 if format_type.upper() == "T20" else +12
        chase_boost = +5
        spin_penalty = "Mild (-8% spin turn; seamers still extract cutter grip if bowled into the pitch)"
    else:
        par_shift = -4 if format_type.upper() == "T20" else -8
        chase_boost = -3
        spin_penalty = "None (dry ball retains full seam/spin grip and variable bounce)"

    adj_par = (base_1st + par_shift) if format_type.upper() == "T20" else int((base_1st * 1.65) + par_shift)
    adj_chase_pct = max(25, min(80, base_chase_win + chase_boost))
    return (
        f"Venue: {venue['name'] if venue else venue_name} | Format: {format_type.upper()} | Dew: {dew_level}\n"
        f"Dew-Adjusted Competitive 1st-Innings Par: {adj_par}\n"
        f"Dew-Adjusted Chasing Win Rate: {adj_chase_pct}%\n"
        f"Baseline Spin Wicket Share: {spin_share}%\n"
        f"Ball & Grip Impact: {spin_penalty}"
    )


VENUE_TOOLS = [lookup_venue, dew_par]


# =====================================================================
# 2. Matchup & Sabermetrics Agent Tools
# =====================================================================

@tool
def player_splits(player_name: str) -> str:
    """Retrieve batting phase strike rates (PP/Middle/Death), pace/spin splits, and bowling economies for a player."""
    player = resolve_player(player_name)
    if not player:
        known = ", ".join(p["name"] for p in PLAYERS.values())
        return f"Player '{player_name}' not in telemetry DB. Available players: {known}"

    lines = [
        f"Player: {player['name']} ({player['team']}) | Role: {player['role']}",
        f"Batting Hand: {player['batting_hand']} | Bowling Style: {player['bowling_style']}",
    ]
    b = player.get("batting")
    if b:
        lines.append(
            f"Batting Splits -> PP SR: {b['pp_sr']}, Middle SR: {b['mid_sr']}, Death SR: {b['death_sr']}, "
            f"Avg: {b['overall_avg']}, Boundary%: {b['boundary_pct']}%, Dot%: {b['dot_pct']}%"
        )
        lines.append(
            f"Matchup SR -> vs Pace: {b['vs_pace_sr']}, vs Left-Arm Pace: {b['vs_left_arm_pace_sr']}, "
            f"vs Off-Spin: {b['vs_off_spin_sr']}, vs Leg-Spin: {b['vs_leg_spin_sr']}, "
            f"vs Left-Arm Orthodox: {b['vs_left_arm_orthodox_sr']}"
        )
        lines.append(f"Strengths: {b['strengths']}")
        lines.append(f"Vulnerabilities: {b['weaknesses']}")

    bw = player.get("bowling")
    if bw:
        lines.append(
            f"Bowling Splits -> PP Econ: {bw['pp_econ']}, Middle Econ: {bw['mid_econ']}, "
            f"Death Econ: {bw['death_econ']}, Wicket SR: {bw['wicket_sr']} balls/wkt"
        )
        lines.append(f"vs LHB Econ: {bw['vs_lhb_econ']} | vs RHB Econ: {bw['vs_rhb_econ']}")
        lines.append(f"Signature Deliveries: {bw['signature_deliveries']}")

    return "\n".join(lines)


@tool
def matchup_edge(batter_name: str, bowler_name_or_style: str) -> str:
    """Compute head-to-head tactical matchup edge between a batter and a specific bowler (or bowling style)."""
    batter = resolve_player(batter_name)
    if not batter or not batter.get("batting"):
        return f"Batter '{batter_name}' batting telemetry not found."

    b = batter["batting"]
    bowler = resolve_player(bowler_name_or_style)
    style_text = (bowler["bowling_style"] if bowler else bowler_name_or_style).lower()

    if "left-arm" in style_text and ("fast" in style_text or "seam" in style_text or "pace" in style_text):
        matchup_sr = b["vs_left_arm_pace_sr"]
        style_label = "Left-Arm Pace"
    elif "left-arm" in style_text and ("wrist" in style_text or "chinaman" in style_text or "leg" in style_text):
        matchup_sr = int((b["vs_leg_spin_sr"] + b["vs_left_arm_orthodox_sr"]) / 2)
        style_label = "Left-Arm Wrist Spin"
    elif "left-arm" in style_text and ("orthodox" in style_text or "spin" in style_text):
        matchup_sr = b["vs_left_arm_orthodox_sr"]
        style_label = "Left-Arm Orthodox Spin"
    elif "leg" in style_text or "wrist" in style_text or "mystery" in style_text:
        matchup_sr = b["vs_leg_spin_sr"]
        style_label = "Leg-Spin / Mystery Spin"
    elif "off" in style_text:
        matchup_sr = b["vs_off_spin_sr"]
        style_label = "Off-Spin"
    else:
        matchup_sr = b["vs_pace_sr"]
        style_label = "Right-Arm Pace"

    bowler_econ = None
    if bowler and bowler.get("bowling"):
        bw = bowler["bowling"]
        bowler_econ = bw["vs_lhb_econ"] if batter["batting_hand"] == "LHB" else bw["vs_rhb_econ"]

    expected_rpo = round((matchup_sr / 100.0) * 6.0, 2)
    if bowler_econ is not None:
        blended_rpo = round((expected_rpo + bowler_econ) / 2.0, 2)
    else:
        blended_rpo = expected_rpo

    edge = "Batter Advantage" if blended_rpo >= 8.8 else ("Bowler Advantage" if blended_rpo <= 7.4 else "Balanced Contest")
    bowler_display = bowler["name"] if bowler else bowler_name_or_style
    return (
        f"Matchup: {batter['name']} ({batter['batting_hand']}) vs {bowler_display} ({style_label})\n"
        f"Batter Historical SR vs {style_label}: {matchup_sr} (implies {expected_rpo} RPO)\n"
        f"Bowler Econ vs {batter['batting_hand']}: {bowler_econ if bowler_econ is not None else 'N/A'}\n"
        f"Blended Expected Run Rate: {blended_rpo} RPO -> Verdict: {edge}\n"
        f"Batter Vulnerability Note: {b['weaknesses']}\n"
        f"Bowler Weapon Note: {bowler['bowling']['signature_deliveries'] if (bowler and bowler.get('bowling')) else 'Standard style variations'}"
    )


@tool
def win_prob(
    runs_needed: int,
    balls_remaining: int,
    wickets_in_hand: int,
    pitch_difficulty: str = "Balanced",
    dew_level: str = "Moderate",
) -> str:
    """Compute deterministic chasing win probability, required run rate (RRR), and tactical aggression index."""
    if balls_remaining <= 0 or runs_needed <= 0:
        return (
            "Pre-match or target already achieved (no live chase in progress). "
            "Use venue par scores and phase strike rates for pre-match planning."
        )

    rrr = (runs_needed / balls_remaining) * 6.0
    overs_left = balls_remaining / 6.0

    # Resource-adjusted logistic win probability calibrated for T20/ODI chases
    # Baseline comfortable RRR scales with wickets in hand and balls remaining
    wicket_factor = (wickets_in_hand - 5) * 0.42
    rrr_pressure = (rrr - 9.2) * 0.45

    pitch_adj = 0.0
    pd = pitch_difficulty.lower()
    if "grip" in pd or "slow" in pd or "turn" in pd or "tough" in pd:
        pitch_adj = -0.55
    elif "flat" in pd or "true" in pd or "batting" in pd:
        pitch_adj = +0.45

    dew_adj = 0.0
    dl = dew_level.lower()
    if "high" in dl:
        dew_adj = +0.45
    elif "low" in dl:
        dew_adj = -0.20

    logit = 0.55 + wicket_factor - rrr_pressure + pitch_adj + dew_adj
    chase_win_prob = round(100.0 / (1.0 + math.exp(-logit)), 1)
    defend_win_prob = round(100.0 - chase_win_prob, 1)

    if rrr >= 13.5:
        tempo_mode = "All-Out Boundary Hunt (need >=2 boundaries per over; minimize dots)"
    elif rrr >= 10.5:
        tempo_mode = "Controlled Aggression (1 boundary + 4-5 rotated runs per over; target weakest bowler)"
    else:
        tempo_mode = "Risk-Managed Accumulation (high-percentage gaps; protect wickets against strike bowler)"

    return (
        f"Chase Telemetry: Need {runs_needed} off {balls_remaining} balls ({overs_left:.1f} overs), {wickets_in_hand} wkts left\n"
        f"Required Run Rate (RRR): {rrr:.2f} RPO\n"
        f"Chasing Win Probability: {chase_win_prob}% | Defending Win Probability: {defend_win_prob}%\n"
        f"Recommended Tempo Mode: {tempo_mode}"
    )


SABERMETRICS_TOOLS = [player_splits, matchup_edge, win_prob]


# =====================================================================
# 3. Risk & Constraint Auditor Tools
# =====================================================================

@tool
def audit_quotas(
    match_format: str,
    overs_remaining_in_innings: int,
    bowler_quotas_note: str,
) -> str:
    """Verify ICC T20/ODI bowling max-over caps, powerplay fielding restrictions, and minimum bowler coverage."""
    fmt = match_format.upper().strip()
    max_per_bowler = 4 if "T20" in fmt else 10
    pp_overs = "Overs 1-6 (max 2 fielders outside 30-yard circle)" if "T20" in fmt else "PP1: 1-10 (max 2 outside), PP2: 11-40 (max 4 outside), PP3: 41-50 (max 5 outside)"
    non_pp_cap = "Max 5 fielders outside circle in overs 7-20 (slow over-rate penalty reduces to 4 outside)" if "T20" in fmt else "See phase rules above"

    min_bowlers_needed = math.ceil(max(1, overs_remaining_in_innings) / max_per_bowler)
    return (
        f"Format Laws ({fmt}):\n"
        f"- Max Overs Per Bowler: {max_per_bowler}\n"
        f"- Overs Remaining to Cover: {overs_remaining_in_innings} (requires at least {min_bowlers_needed} eligible bowlers with quota)\n"
        f"- Fielding Restrictions: {pp_overs} | Post-PP: {non_pp_cap}\n"
        f"- Stated Quota Context to Enforce: {bowler_quotas_note}\n"
        f"Audit Rule: NEVER assign a bowler more than their remaining quota or consecutive overs from the same end."
    )


@tool
def collapse_risk(
    runs_needed: int,
    balls_remaining: int,
    wickets_in_hand: int,
    expected_dot_pct: float = 31.0,
) -> str:
    """Assess batting collapse hazard, tail exposure threshold, and safe boundary-vs-rotation ratio."""
    if balls_remaining <= 0 or runs_needed <= 0:
        return (
            "Pre-match / baseline risk note: Preserve at least 6 wickets entering over 15 in T20 "
            "to unlock death-over acceleration (average +38 SR jump when 6+ wickets are in hand)."
        )

    rrr = (runs_needed / balls_remaining) * 6.0
    recognized_batters_buffer = max(0, wickets_in_hand - 3)  # assume bottom 3 are specialist bowlers
    expected_dots = round(balls_remaining * (expected_dot_pct / 100.0), 1)
    scoring_balls = max(1.0, balls_remaining - expected_dots)
    needed_per_scoring_ball = round(runs_needed / scoring_balls, 2)

    if wickets_in_hand <= 3 and rrr > 10.5:
        risk_tier = "CRITICAL COLLAPSE RISK (tail exposed; 1 wicket drops win prob sharply — protect strike)"
    elif wickets_in_hand <= 5 and rrr > 11.5:
        risk_tier = "HIGH RISK (must target 1-2 favorable matchups while keeping a set batter to over 19)"
    else:
        risk_tier = "CONTROLLED RISK (sufficient batting depth to absorb 1 wicket while maintaining tempo)"

    return (
        f"Collapse & Risk Audit:\n"
        f"- Wickets in Hand: {wickets_in_hand} (est. {recognized_batters_buffer} recognized batting pairs/cushions before tail)\n"
        f"- At {expected_dot_pct:.0f}% dot rate -> ~{expected_dots} dots & ~{scoring_balls:.1f} scoring balls left\n"
        f"- Required Yield on Scoring Balls: {needed_per_scoring_ball} runs per scoring delivery\n"
        f"- Risk Tier: {risk_tier}"
    )


CONSTRAINT_TOOLS = [audit_quotas, collapse_risk]
