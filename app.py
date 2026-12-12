"""
CricIQ War Room — Multi-Agent Cricket Analytics, Match Intelligence & Strategic Decision-Making

Streamlit application powered by LangGraph and Groq (`openai/gpt-oss-120b`).
Combines:
  1. Tactical Router (structured JSON Schema classification)
  2. Orchestrator + 3 Parallel Tool-Equipped Specialist Agents via LangGraph Send()
  3. Head Coach Synthesizer + 3-Reviewer Parallel Tactical Jury with Majority Vote & Fix Loop
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents.graph import MAX_REWRITES, run_war_room
from agents.llm import MODEL_ID, get_groq_api_key
from data.cricket_db import PLAYERS, PRESET_SCENARIOS, VENUES, resolve_venue

# =====================================================================
# Page Config & Custom Styling
# =====================================================================

st.set_page_config(
    page_title="CricIQ War Room | Multi-Agent Cricket Intelligence",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .hero-box {
            background: linear-gradient(135deg, #064E3B 0%, #0F172A 65%, #1E293B 100%);
            border: 1px solid #10B98144;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
        }
        .hero-title {
            font-size: 1.75rem;
            font-weight: 800;
            color: #ECFDF5;
            margin: 0;
        }
        .hero-sub {
            color: #A7F3D0;
            font-size: 0.95rem;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }
        .pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.4rem;
            margin-top: 0.5rem;
            background: #10B98122;
            color: #6EE7B7;
            border: 1px solid #10B98155;
        }
        .specialist-card {
            background: #111827;
            border: 1px solid #1F2937;
            border-top: 3px solid #10B981;
            border-radius: 10px;
            padding: 1rem;
            height: 100%;
        }
        .jury-pass {
            background: #064E3B44;
            border: 1px solid #10B98188;
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
        .jury-fail {
            background: #7F1D1D44;
            border: 1px solid #EF444488;
            border-radius: 10px;
            padding: 0.85rem 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================================
# Helper Functions
# =====================================================================

ARCHITECTURE_DOT = """
digraph CricIQ {
    rankdir=TB;
    bgcolor="transparent";
    node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10, color="#10B981", fontcolor="#F9FAFB", fillcolor="#111827"];
    edge [color="#6EE7B7", arrowsize=0.7];

    start [label="START\\nMatch Query", shape=ellipse, fillcolor="#064E3B"];
    router [label="1. Tactical Router\\n(JSON Schema Strict)"];
    orch [label="2. Strategy Orchestrator\\n(Dynamic 3-Way Split)"];

    venue [label="3a. Pitch & Venue\\nAnalyst (Tools)", fillcolor="#0F2922"];
    saber [label="3b. Matchup &\\nSabermetrics (Tools)", fillcolor="#0F2922"];
    risk [label="3c. Risk & Quota\\nAuditor (Tools)", fillcolor="#0F2922"];

    coach [label="4. Head Coach\\nSynthesizer", fillcolor="#1E293B"];

    j1 [label="5a. Jury: Stats\\nAccuracy", fillcolor="#172554", color="#60A5FA"];
    j2 [label="5b. Jury: Cricket\\nLaws & Quotas", fillcolor="#172554", color="#60A5FA"];
    j3 [label="5c. Jury: Realism\\n& Plan B", fillcolor="#172554", color="#60A5FA"];

    tally [label="6. Majority Vote\\n(>= 2/3 PASS)", shape=diamond, fillcolor="#312E81", color="#A78BFA"];
    end [label="END\\nVerified Blueprint", shape=ellipse, fillcolor="#064E3B"];

    start -> router -> orch;
    orch -> venue [label="Send()"];
    orch -> saber [label="Send()"];
    orch -> risk [label="Send()"];
    venue -> coach;
    saber -> coach;
    risk -> coach;
    coach -> j1;
    coach -> j2;
    coach -> j3;
    j1 -> tally;
    j2 -> tally;
    j3 -> tally;
    tally -> coach [label="FAIL (revise)", color="#F87171", style=dashed];
    tally -> end [label="PASS"];
}
"""


def compute_quick_win_prob(runs: int, balls: int, wickets: int, venue_name: str, dew: str) -> float | None:
    if runs <= 0 or balls <= 0:
        return None
    rrr = (runs / balls) * 6.0
    v = resolve_venue(venue_name)
    pitch_adj = -0.55 if (v and v["spin_wicket_share_pct"] >= 50) else 0.25
    dew_adj = 0.45 if dew == "High" else (-0.20 if dew == "Low" else 0.0)
    logit = 0.55 + (wickets - 5) * 0.42 - (rrr - 9.2) * 0.45 + pitch_adj + dew_adj
    return round(100.0 / (1.0 + math.exp(-logit)), 1)


def init_session_state() -> None:
    default_name = list(PRESET_SCENARIOS.keys())[0]
    default = PRESET_SCENARIOS[default_name]
    defaults: dict[str, Any] = {
        "preset_choice": default_name,
        "match_format": default["format"],
        "venue": default["venue"],
        "dew_level": default["dew"],
        "runs_needed": default["runs_needed"],
        "balls_remaining": default["balls_remaining"],
        "wickets_in_hand": default["wickets_in_hand"],
        "prompt": default["prompt"],
        "last_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset() -> None:
    choice = st.session_state["preset_choice"]
    if choice in PRESET_SCENARIOS:
        s = PRESET_SCENARIOS[choice]
        st.session_state["match_format"] = s["format"]
        st.session_state["venue"] = s["venue"]
        st.session_state["dew_level"] = s["dew"]
        st.session_state["runs_needed"] = s["runs_needed"]
        st.session_state["balls_remaining"] = s["balls_remaining"]
        st.session_state["wickets_in_hand"] = s["wickets_in_hand"]
        st.session_state["prompt"] = s["prompt"]


init_session_state()

# =====================================================================
# Sidebar — Scenario Controls & Architecture
# =====================================================================

with st.sidebar:
    st.markdown("### 🏏 CricIQ War Room Controls")
    st.caption(f"Engine: **Groq** · `{MODEL_ID}`")

    st.selectbox(
        "Load Preset Match Scenario",
        options=list(PRESET_SCENARIOS.keys()),
        key="preset_choice",
        on_change=apply_preset,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.selectbox("Format", ["T20", "ODI"], key="match_format")
    with col_b:
        st.selectbox("Dew Level", ["Low", "Moderate", "High"], key="dew_level")

    venue_names = [v["name"].split(" (")[0].replace(" Stadium", "") for v in VENUES.values()]
    venue_options = ["Chepauk", "Wankhede", "Chinnaswamy", "Ahmedabad", "Eden Gardens", "MCG", "Lord's", "Dubai"]
    if st.session_state["venue"] not in venue_options:
        st.session_state["venue"] = venue_options[0]
    st.selectbox("Venue", venue_options, key="venue")

    st.markdown("#### Live Chase Telemetry *(set 0 for Pre-Match)*")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.number_input("Runs Needed", min_value=0, max_value=450, step=1, key="runs_needed")
    with c2:
        st.number_input("Balls Left", min_value=0, max_value=300, step=1, key="balls_remaining")
    with c3:
        st.number_input("Wkts Left", min_value=1, max_value=10, step=1, key="wickets_in_hand")

    reasoning_effort = st.select_slider(
        "Model Reasoning Effort",
        options=["low", "medium", "high"],
        value="low",
        help="Higher reasoning improves deep tactical nuance at slightly higher latency.",
    )

    st.divider()
    st.markdown("#### Multi-Agent Graph Topology")
    st.graphviz_chart(ARCHITECTURE_DOT, use_container_width=True)


# =====================================================================
# Hero Banner & API Key Guard
# =====================================================================

st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">🏏 CricIQ War Room — Multi-Agent Match Intelligence</p>
        <p class="hero-sub">
            Router → Orchestrator → 3 Parallel Tool-Equipped Specialists → Head Coach Synthesizer → 3-Reviewer Majority Jury
        </p>
        <span class="pill">Groq · openai/gpt-oss-120b</span>
        <span class="pill">LangGraph Parallel Send()</span>
        <span class="pill">Strict JSON Schema Routing</span>
        <span class="pill">3-Judge Maker-Checker Loop</span>
    </div>
    """,
    unsafe_allow_html=True,
)

api_key = get_groq_api_key()
if not api_key:
    st.error(
        "**GROQ_API_KEY is missing.** Add `GROQ_API_KEY = \"gsk_...\"` to `.streamlit/secrets.toml` locally "
        "or under **App Settings → Secrets** on Streamlit Community Cloud."
    )

# =====================================================================
# Tactical Input Panel
# =====================================================================

st.text_area(
    "Coach / Analyst Tactical Question",
    key="prompt",
    height=115,
    placeholder="Describe the live match situation, target, remaining bowler quotas, or pre-match XI dilemma...",
)

col_btn, col_info = st.columns([1, 3])
with col_btn:
    run_clicked = st.button(
        "🚀 Run Tactical War Room",
        type="primary",
        use_container_width=True,
        disabled=not bool(api_key),
    )
with col_info:
    quick_wp = compute_quick_win_prob(
        st.session_state["runs_needed"],
        st.session_state["balls_remaining"],
        st.session_state["wickets_in_hand"],
        st.session_state["venue"],
        st.session_state["dew_level"],
    )
    if quick_wp is not None:
        rrr = round((st.session_state["runs_needed"] / st.session_state["balls_remaining"]) * 6.0, 2)
        st.info(
            f"**Live Telemetry Snapshot:** Required Run Rate **{rrr} RPO** · "
            f"Baseline Chasing Win Probability **{quick_wp}%** · Venue **{st.session_state['venue']}**"
        )
    else:
        st.info(
            f"**Pre-Match / Matchup Mode:** Venue **{st.session_state['venue']}** · "
            f"Format **{st.session_state['match_format']}** · Dew **{st.session_state['dew_level']}**"
        )

if run_clicked:
    if not st.session_state["prompt"].strip():
        st.warning("Please enter a tactical scenario before running the War Room.")
    else:
        with st.status("Executing Multi-Agent Cricket War Room on Groq (`openai/gpt-oss-120b`)...", expanded=True) as status_box:
            st.write("1. Classifying scenario via Tactical Router (`json_schema` strict)...")
            st.write("2. Orchestrating & fanning out to 3 parallel specialists (Venue, Sabermetrics, Constraints)...")
            st.write("3. Synthesizing Head Coach Blueprint & running 3-Reviewer Majority Jury...")
            try:
                result = run_war_room(
                    request=st.session_state["prompt"].strip(),
                    match_format=st.session_state["match_format"],
                    venue=st.session_state["venue"],
                    dew_level=st.session_state["dew_level"],
                    runs_needed=int(st.session_state["runs_needed"]),
                    balls_remaining=int(st.session_state["balls_remaining"]),
                    wickets_in_hand=int(st.session_state["wickets_in_hand"]),
                    reasoning_effort=reasoning_effort,
                )
                st.session_state["last_result"] = result
                status_box.update(
                    label=f"War Room Complete in {result['total_duration_s']}s (saved ~{result['parallel_saved_s']}s via parallelism)",
                    state="complete",
                    expanded=False,
                )
            except Exception as exc:
                status_box.update(label="War Room execution failed", state="error", expanded=True)
                st.exception(exc)


# =====================================================================
# Results & Analytics Tabs
# =====================================================================

tab_blueprint, tab_specialists, tab_jury, tab_analytics = st.tabs(
    [
        "🎯 Tactical Blueprint",
        "🔬 Parallel Specialist Reports",
        "⚖️ 3-Reviewer Jury & Trace",
        "📊 Cricket Analytics Explorer",
    ]
)

res = st.session_state.get("last_result")

with tab_blueprint:
    if not res:
        st.info("Click **🚀 Run Tactical War Room** above to generate a verified match blueprint.")
    else:
        latest_votes = res.get("votes", [])[-3:]
        passes = sum(1 for v in latest_votes if v["passed"])
        verdict_label = f"PASS ({passes}/3)" if res["passed"] else f"BEST EFFORT ({passes}/3)"

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Tactical Route", res["route"])
        m2.metric("Jury Verdict", verdict_label)
        m3.metric("Revisions", f"{res['rewrites']} / {MAX_REWRITES}")
        m4.metric("Total Latency", f"{res['total_duration_s']}s")
        m5.metric("Parallel Time Saved", f"~{res['parallel_saved_s']}s")

        st.caption(f"**Router Rationale:** {res['route_reason']}")
        st.divider()
        st.markdown(res["blueprint"])

        st.download_button(
            label="📥 Download Tactical Blueprint (.md)",
            data=(
                f"# CricIQ War Room Blueprint\n\n"
                f"**Route:** {res['route']}  \n"
                f"**Verdict:** {verdict_label} (Revisions: {res['rewrites']})  \n\n"
                f"{res['blueprint']}\n"
            ),
            file_name="criciq_tactical_blueprint.md",
            mime="text/markdown",
        )

with tab_specialists:
    if not res:
        st.info("Run the War Room to inspect the 3 concurrent specialist reports and their tool invocations.")
    else:
        reports = res.get("specialist_reports", [])
        cols = st.columns(len(reports) if reports else 1)
        for col, rep in zip(cols, reports):
            with col:
                tools_str = ", ".join(f"`{t}`" for t in rep["tools_used"]) if rep["tools_used"] else "_none_"
                st.markdown(f"#### {rep['title']}")
                st.caption(f"⏱️ {rep['duration_s']}s · 🔧 Tools: {tools_str}")
                st.markdown(rep["report"])

with tab_jury:
    if not res:
        st.info("Run the War Room to inspect the 3-Reviewer Majority Jury votes and execution trace.")
    else:
        st.markdown("#### 3-Reviewer Tactical Jury Votes")
        votes = res.get("votes", [])
        rounds = sorted({v["round"] for v in votes})
        for rnd in rounds:
            st.markdown(f"**Round {rnd}**")
            round_votes = [v for v in votes if v["round"] == rnd]
            jcols = st.columns(3)
            for jcol, v in zip(jcols, round_votes):
                css_cls = "jury-pass" if v["passed"] else "jury-fail"
                badge = "✅ PASS" if v["passed"] else "❌ FAIL"
                with jcol:
                    st.markdown(
                        f"""
                        <div class="{css_cls}">
                            <strong>{v['reviewer']}</strong><br/>
                            <span>{badge} · ⏱️ {v['duration_s']}s</span>
                            <p style="margin-top:0.45rem;margin-bottom:0;font-size:0.9rem;">{v['critique']}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.write("")

        st.divider()
        st.markdown("#### Execution Trace Timeline")
        for idx, step in enumerate(res.get("trace", []), start=1):
            st.markdown(f"`{idx:02d}` {step}")

with tab_analytics:
    st.markdown("#### Ground-Truth Telemetry Powering Our Specialist Tools")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("##### Venue Pace vs Spin Wicket Share & Chasing Win %")
        venue_rows = [
            {
                "Venue": v["name"].split(" (")[0].replace(" Stadium", ""),
                "1st Inn Par": v["avg_1st_innings_t20"],
                "Pace Wkt %": v["pace_wicket_share_pct"],
                "Spin Wkt %": v["spin_wicket_share_pct"],
                "Chasing Win %": v["chasing_win_pct"],
            }
            for v in VENUES.values()
        ]
        vdf = pd.DataFrame(venue_rows)
        fig_venue = go.Figure(
            data=[
                go.Bar(name="Pace Wkt %", x=vdf["Venue"], y=vdf["Pace Wkt %"], marker_color="#38BDF8"),
                go.Bar(name="Spin Wkt %", x=vdf["Venue"], y=vdf["Spin Wkt %"], marker_color="#10B981"),
                go.Scatter(
                    name="Chasing Win %",
                    x=vdf["Venue"],
                    y=vdf["Chasing Win %"],
                    mode="lines+markers",
                    line=dict(color="#FBBF24", width=3),
                ),
            ]
        )
        fig_venue.update_layout(
            barmode="stack",
            template="plotly_dark",
            height=380,
            margin=dict(l=20, r=20, t=30, b=30),
            legend=dict(orientation="h", y=1.12),
        )
        st.plotly_chart(fig_venue, use_container_width=True)

    with col_right:
        st.markdown("##### Batter Phase & Matchup Strike Rate Explorer")
        batters = [p["name"] for p in PLAYERS.values() if p.get("batting")]
        selected_batters = st.multiselect(
            "Select Batters to Compare",
            options=batters,
            default=["Virat Kohli", "Suryakumar Yadav", "Heinrich Klaasen", "Travis Head"],
        )
        if selected_batters:
            metrics = ["pp_sr", "mid_sr", "death_sr", "vs_pace_sr", "vs_leg_spin_sr", "vs_left_arm_orthodox_sr"]
            labels = ["Powerplay", "Middle", "Death", "vs Pace", "vs Leg-Spin", "vs LA Orthodox"]
            fig_bat = go.Figure()
            for bname in selected_batters:
                p = next(pl for pl in PLAYERS.values() if pl["name"] == bname)
                b = p["batting"]
                fig_bat.add_trace(
                    go.Bar(
                        name=bname,
                        x=labels,
                        y=[b[m] for m in metrics],
                    )
                )
            fig_bat.update_layout(
                barmode="group",
                template="plotly_dark",
                height=340,
                yaxis_title="Strike Rate",
                margin=dict(l=20, r=20, t=20, b=30),
                legend=dict(orientation="h", y=1.15),
            )
            st.plotly_chart(fig_bat, use_container_width=True)

    st.markdown("##### Bowler Economy Matrix (PP / Middle / Death)")
    bowler_rows = [
        {
            "Bowler": p["name"],
            "Style": p["bowling_style"],
            "PP Econ": p["bowling"]["pp_econ"],
            "Middle Econ": p["bowling"]["mid_econ"],
            "Death Econ": p["bowling"]["death_econ"],
            "Wicket SR (balls/wkt)": p["bowling"]["wicket_sr"],
            "Signature Weapon": p["bowling"]["signature_deliveries"],
        }
        for p in PLAYERS.values()
        if p.get("bowling")
    ]
    st.dataframe(pd.DataFrame(bowler_rows), use_container_width=True, hide_index=True)
