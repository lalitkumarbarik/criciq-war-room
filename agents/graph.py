"""
CricIQ War Room Multi-Agent Graph (LangGraph + Groq openai/gpt-oss-120b).

Combines three multi-agent patterns practiced in Mission 7:
  1. Tactical Router (structured JSON Schema classification)
  2. Orchestrator + Parallel Heterogeneous Specialists via LangGraph Send()
     - Pitch, Venue & Weather Analyst (VENUE_TOOLS)
     - Matchup & Sabermetrics Agent (SABERMETRICS_TOOLS)
     - Risk & Constraint Auditor (CONSTRAINT_TOOLS)
  3. Head Coach Combiner + 3-Reviewer Parallel Jury with Majority Vote & Fix Loop
"""

from __future__ import annotations

import operator
import time
from typing import Annotated, Any, Literal

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from agents.llm import get_groq_model, structured_llm
from agents.tools import CONSTRAINT_TOOLS, SABERMETRICS_TOOLS, VENUE_TOOLS

MAX_REWRITES = 2


# =====================================================================
# Structured Schemas (constrained decoding via json_schema strict=True)
# =====================================================================

class RouteDecision(BaseModel):
    reason: str = Field(description="One short sentence explaining why this tactical route fits.")
    route: Literal["live_chase_defense", "pre_match_xi", "player_matchup"] = Field(
        description=(
            "'live_chase_defense' for in-match run chases or defending targets; "
            "'pre_match_xi' for team selection, batting order, or toss/venue strategy; "
            "'player_matchup' for head-to-head batter vs bowler battles and field plans."
        )
    )


class OrchestrationPlan(BaseModel):
    venue_task: str = Field(description="Specific instruction for the Pitch, Venue & Weather Analyst.")
    matchup_task: str = Field(description="Specific instruction for the Matchup & Sabermetrics Agent.")
    constraint_task: str = Field(description="Specific instruction for the Risk & Constraint Auditor.")


class JuryVote(BaseModel):
    passed: bool = Field(description="True only if the blueprint passes this reviewer's strict check.")
    critique: str = Field(description="Specific issue to fix in one sentence, or 'Approved'.")


# =====================================================================
# Graph State
# =====================================================================

class WarRoomState(TypedDict):
    request: str
    match_format: str
    venue: str
    dew_level: str
    runs_needed: int
    balls_remaining: int
    wickets_in_hand: int
    reasoning_effort: str
    route: str
    route_reason: str
    plan: list[dict[str, str]]
    specialist_reports: Annotated[list[dict[str, Any]], operator.add]
    blueprint: str
    votes: Annotated[list[dict[str, Any]], operator.add]
    passed: bool
    rewrites: int
    trace: Annotated[list[str], operator.add]


class SpecialistSlice(TypedDict):
    specialist_key: str
    instruction: str
    request: str
    match_format: str
    venue: str
    dew_level: str
    runs_needed: int
    balls_remaining: int
    wickets_in_hand: int
    reasoning_effort: str


def _extract_tool_names(messages: list[Any]) -> list[str]:
    names: list[str] = []
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
                if name and name not in names:
                    names.append(name)
    return names


def _context_banner(state: dict[str, Any]) -> str:
    chase_line = (
        f"Live Chase State: {state['runs_needed']} runs needed off {state['balls_remaining']} balls, "
        f"{state['wickets_in_hand']} wickets in hand"
        if state["runs_needed"] > 0 and state["balls_remaining"] > 0
        else "Phase: Pre-Match / General Matchup (no active target chase)"
    )
    return (
        f"Format: {state['match_format']} | Venue Hint: {state['venue']} | Dew: {state['dew_level']}\n"
        f"{chase_line}\n"
        f"Coach Request: {state['request']}"
    )


# =====================================================================
# Graph Nodes
# =====================================================================

def tactical_router(state: WarRoomState) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = get_groq_model(temperature=0.0, max_tokens=250, reasoning_effort=state["reasoning_effort"])
    router_llm = structured_llm(model, RouteDecision)
    decision = router_llm.invoke(
        "Classify this cricket strategy request into the best tactical war-room workflow.\n\n"
        + _context_banner(state)
    )
    dt = round(time.perf_counter() - t0, 2)
    return {
        "route": decision.route,
        "route_reason": decision.reason,
        "trace": [f"[Router | {dt}s] Routed to '{decision.route}' — {decision.reason}"],
    }


def orchestrator(state: WarRoomState) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = get_groq_model(temperature=0.0, max_tokens=400, reasoning_effort=state["reasoning_effort"])
    planner_llm = structured_llm(model, OrchestrationPlan)
    plan = planner_llm.invoke(
        f"You are the Cricket Strategy Orchestrator for route '{state['route']}'.\n"
        "Break this tactical request into three parallel, non-overlapping specialist briefs:\n"
        "1. venue_task: pitch soil, pace/spin bias, dew impact, and phase par scores.\n"
        "2. matchup_task: player phase splits, batter-vs-bowler matchups, and win probability.\n"
        "3. constraint_task: bowling quota rules (4-over T20 / 10-over ODI caps), powerplay rules, and collapse risk.\n\n"
        + _context_banner(state)
    )
    tasks = [
        {"specialist_key": "venue_analyst", "instruction": plan.venue_task},
        {"specialist_key": "sabermetrics_analyst", "instruction": plan.matchup_task},
        {"specialist_key": "constraint_auditor", "instruction": plan.constraint_task},
    ]
    dt = round(time.perf_counter() - t0, 2)
    return {
        "plan": tasks,
        "trace": [f"[Orchestrator | {dt}s] Dispatched 3 parallel specialist workstreams"],
    }


def fan_out_specialists(state: WarRoomState) -> list[Send]:
    sends: list[Send] = []
    for item in state["plan"]:
        sends.append(
            Send(
                item["specialist_key"],
                {
                    "specialist_key": item["specialist_key"],
                    "instruction": item["instruction"],
                    "request": state["request"],
                    "match_format": state["match_format"],
                    "venue": state["venue"],
                    "dew_level": state["dew_level"],
                    "runs_needed": state["runs_needed"],
                    "balls_remaining": state["balls_remaining"],
                    "wickets_in_hand": state["wickets_in_hand"],
                    "reasoning_effort": state["reasoning_effort"],
                },
            )
        )
    return sends


def _run_specialist(
    state: SpecialistSlice,
    title: str,
    tools: list[Any],
    system_prompt: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = get_groq_model(temperature=0.0, max_tokens=380, reasoning_effort=state["reasoning_effort"])
    agent = create_agent(model=model, tools=tools, system_prompt=system_prompt)
    tool_names_allowed = ", ".join(t.name for t in tools)
    prompt = (
        f"Assignment: {state['instruction']}\n"
        f"Available tools (use exact names, batch calls together when possible): {tool_names_allowed}\n\n"
        f"{_context_banner(state)}"
    )
    try:
        res = agent.invoke({"messages": [HumanMessage(content=prompt)]})
        tools_used = _extract_tool_names(res["messages"])
        content = str(res["messages"][-1].content).strip()
    except Exception:
        # Retry once with explicit strict tool-name reminder if Groq rejects a malformed tool call
        try:
            retry_prompt = (
                f"CRITICAL: Only call tools from [{tool_names_allowed}] with exact names.\n\n{prompt}"
            )
            res = agent.invoke({"messages": [HumanMessage(content=retry_prompt)]})
            tools_used = _extract_tool_names(res["messages"])
            content = str(res["messages"][-1].content).strip()
        except Exception:
            tools_used = []
            reply = model.invoke(f"{system_prompt}\n\n{prompt}")
            content = str(reply.content).strip()

    dt = round(time.perf_counter() - t0, 2)
    return {
        "specialist_reports": [
            {
                "key": state["specialist_key"],
                "title": title,
                "tools_used": tools_used,
                "duration_s": dt,
                "report": content,
            }
        ],
        "trace": [f"[{title} | {dt}s] Tools called: {', '.join(tools_used) if tools_used else 'direct fallback'}"],
    }


def venue_analyst(state: SpecialistSlice) -> dict[str, Any]:
    return _run_specialist(
        state=state,
        title="Pitch, Venue & Weather Analyst",
        tools=VENUE_TOOLS,
        system_prompt=(
            "You are an elite Cricket Pitch, Venue & Weather Analyst. "
            "ALWAYS call `lookup_venue` and `dew_par` first to ground your numbers. "
            "Return 4-5 crisp bullet points covering soil/grip, pace vs spin share, dew impact, "
            "boundaries, and phase par benchmarks using ONLY verified tool outputs."
        ),
    )


def sabermetrics_analyst(state: SpecialistSlice) -> dict[str, Any]:
    return _run_specialist(
        state=state,
        title="Matchup & Sabermetrics Agent",
        tools=SABERMETRICS_TOOLS,
        system_prompt=(
            "You are a Cricket Sabermetrics & Matchup Specialist. "
            "Call `win_prob` (when runs_needed & balls_remaining > 0) and up to 2-3 key `matchup_edge` / `player_splits` "
            "calls in parallel in one step. Keep your final brief to 4-5 sharp bullets (under 140 words) with exact SR/econ/win%."
        ),
    )


def constraint_auditor(state: SpecialistSlice) -> dict[str, Any]:
    return _run_specialist(
        state=state,
        title="Risk & Constraint Auditor",
        tools=CONSTRAINT_TOOLS,
        system_prompt=(
            "You are a Cricket Laws, Quota & Risk Auditor. "
            "ALWAYS call `audit_quotas` and `collapse_risk` first. "
            "Identify exact bowler quota limits, fielding circle rules, collapse thresholds, and "
            "fatal tactical traps to avoid in 4-5 concise bullets."
        ),
    )


def head_coach(state: WarRoomState) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = get_groq_model(temperature=0.1, max_tokens=1400, reasoning_effort=state["reasoning_effort"])

    compiled_briefs = "\n\n".join(
        f"### {rep['title']} (Tools: {', '.join(rep['tools_used']) or 'none'})\n{rep['report']}"
        for rep in state["specialist_reports"]
    )

    if state["rewrites"] == 0:
        task_prompt = (
            "You are the Head Coach & Chief Strategist in the CricIQ War Room.\n"
            "Synthesize the three specialist briefs below into a decisive, broadcast-ready Tactical War Room Blueprint.\n"
            "Structure your answer with these exact markdown headings:\n"
            "### 1. Executive Tactical Call\n"
            "### 2. Phase / Over-by-Over Execution Plan\n"
            "### 3. Matchup & Field/Line Triggers\n"
            "### 4. Contingency Plan (Plan B)\n"
            "### 5. Verified Telemetry Summary\n\n"
            "CRITICAL RULES:\n"
            "- Use ONLY stats, par scores, win probabilities, and bowler quotas present in the specialist briefs or user prompt.\n"
            "- Respect all remaining bowler over quotas and format rules.\n"
            "- Be concrete and decisive (no vague fluff).\n\n"
            f"Route: {state['route']}\n"
            f"{_context_banner(state)}\n\n"
            f"Specialist Reports:\n{compiled_briefs}"
        )
    else:
        last_notes = [
            f"{v['reviewer']}: {v['critique']}"
            for v in state["votes"][-3:]
            if not v["passed"]
        ]
        task_prompt = (
            "You are revising your Tactical War Room Blueprint after the 3-Reviewer Tactical Jury flagged issues.\n"
            f"Issues to fix: {'; '.join(last_notes)}\n\n"
            "Fix every flagged issue precisely while keeping all verified stats and structure intact.\n\n"
            f"Original Request:\n{_context_banner(state)}\n\n"
            f"Specialist Reports:\n{compiled_briefs}\n\n"
            f"Previous Draft:\n{state['blueprint']}"
        )

    reply = model.invoke(task_prompt)
    dt = round(time.perf_counter() - t0, 2)
    version = state["rewrites"] + 1
    return {
        "blueprint": str(reply.content).strip(),
        "trace": [f"[Head Coach Synthesizer | {dt}s] Produced Blueprint v{version}"],
    }


def _make_jury_node(reviewer_name: str, rubric: str):
    def jury_node(state: WarRoomState) -> dict[str, Any]:
        t0 = time.perf_counter()
        model = get_groq_model(temperature=0.0, max_tokens=180, reasoning_effort=state["reasoning_effort"])
        judge = structured_llm(model, JuryVote)
        facts = "\n\n".join(
            f"[{rep['title']}]\n{rep['report'][:900]}" for rep in state["specialist_reports"]
        )
        vote = judge.invoke(
            f"You are {reviewer_name} on a 3-member Cricket Tactical Jury.\n"
            f"Rubric: {rubric}\n\n"
            f"Request Context:\n{_context_banner(state)}\n\n"
            f"Verified Specialist Telemetry:\n{facts}\n\n"
            f"Proposed Blueprint:\n{state['blueprint']}"
        )
        dt = round(time.perf_counter() - t0, 2)
        verdict = "PASS" if vote.passed else "FAIL"
        return {
            "votes": [
                {
                    "round": state["rewrites"] + 1,
                    "reviewer": reviewer_name,
                    "passed": vote.passed,
                    "critique": vote.critique,
                    "duration_s": dt,
                }
            ],
            "trace": [f"[{reviewer_name} | {dt}s] {verdict} — {vote.critique}"],
        }

    return jury_node


jury_stats = _make_jury_node(
    "Jury 1: Stat & Data Accuracy",
    "Check that strike rates, economies, par scores, boundaries, and win probabilities in the blueprint "
    "are consistent with the Verified Specialist Telemetry and do not fabricate contradictory numbers.",
)

jury_rules = _make_jury_node(
    "Jury 2: Laws & Quota Compliance",
    "Check that all bowler over allocations respect stated remaining overs and format max caps (4 overs in T20, "
    "10 in ODI), consecutive-over rules (same bowler cannot bowl back-to-back overs), and powerplay/fielding limits.",
)

jury_realism = _make_jury_node(
    "Jury 3: Tactical Realism & Plan B",
    "Check that the blueprint directly answers every part of the Coach Request, aligns with pitch/dew conditions, "
    "and provides a concrete, actionable Contingency Plan B.",
)


def jury_tally(state: WarRoomState) -> dict[str, Any]:
    latest = state["votes"][-3:]
    passes = sum(1 for v in latest if v["passed"])
    if passes >= 2:
        return {
            "passed": True,
            "trace": [f"[Jury Tally] APPROVED ({passes}/3 majority vote)"],
        }
    new_rewrites = state["rewrites"] + 1
    return {
        "passed": False,
        "rewrites": new_rewrites,
        "trace": [f"[Jury Tally] REJECTED ({passes}/3 passed) — triggering revision #{new_rewrites}"],
    }


def after_tally(state: WarRoomState) -> str:
    if state["passed"] or state["rewrites"] > MAX_REWRITES:
        return "done"
    return "rewrite"


# =====================================================================
# Compile Graph
# =====================================================================

def build_war_room_graph():
    builder = StateGraph(WarRoomState)

    builder.add_node("tactical_router", tactical_router)
    builder.add_node("orchestrator", orchestrator)
    builder.add_node("venue_analyst", venue_analyst)
    builder.add_node("sabermetrics_analyst", sabermetrics_analyst)
    builder.add_node("constraint_auditor", constraint_auditor)
    builder.add_node("head_coach", head_coach)
    builder.add_node("jury_stats", jury_stats)
    builder.add_node("jury_rules", jury_rules)
    builder.add_node("jury_realism", jury_realism)
    builder.add_node("jury_tally", jury_tally)

    builder.add_edge(START, "tactical_router")
    builder.add_edge("tactical_router", "orchestrator")
    builder.add_conditional_edges(
        "orchestrator",
        fan_out_specialists,
        ["venue_analyst", "sabermetrics_analyst", "constraint_auditor"],
    )
    builder.add_edge("venue_analyst", "head_coach")
    builder.add_edge("sabermetrics_analyst", "head_coach")
    builder.add_edge("constraint_auditor", "head_coach")

    builder.add_edge("head_coach", "jury_stats")
    builder.add_edge("head_coach", "jury_rules")
    builder.add_edge("head_coach", "jury_realism")
    builder.add_edge("jury_stats", "jury_tally")
    builder.add_edge("jury_rules", "jury_tally")
    builder.add_edge("jury_realism", "jury_tally")

    builder.add_conditional_edges("jury_tally", after_tally, {"rewrite": "head_coach", "done": END})
    return builder.compile()


WAR_ROOM_GRAPH = build_war_room_graph()


def run_war_room(
    request: str,
    match_format: str = "T20",
    venue: str = "Chepauk",
    dew_level: str = "Low",
    runs_needed: int = 0,
    balls_remaining: int = 0,
    wickets_in_hand: int = 10,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    """Execute the full multi-agent War Room graph and return state + wall-clock timing."""
    t_start = time.perf_counter()
    initial_state: WarRoomState = {
        "request": request,
        "match_format": match_format,
        "venue": venue,
        "dew_level": dew_level,
        "runs_needed": runs_needed,
        "balls_remaining": balls_remaining,
        "wickets_in_hand": wickets_in_hand,
        "reasoning_effort": reasoning_effort,
        "route": "",
        "route_reason": "",
        "plan": [],
        "specialist_reports": [],
        "blueprint": "",
        "votes": [],
        "passed": False,
        "rewrites": 0,
        "trace": [],
    }
    result = WAR_ROOM_GRAPH.invoke(initial_state)
    total_s = round(time.perf_counter() - t_start, 2)

    # Calculate parallel time saved vs sequential execution across specialists & jury
    specialist_sum = round(sum(r["duration_s"] for r in result.get("specialist_reports", [])), 2)
    specialist_wall = round(max((r["duration_s"] for r in result.get("specialist_reports", [])), default=0.0), 2)
    jury_sum = round(sum(v["duration_s"] for v in result.get("votes", [])), 2)
    jury_wall = round(
        sum(
            max(
                (v["duration_s"] for v in result.get("votes", []) if v["round"] == rnd),
                default=0.0,
            )
            for rnd in {v["round"] for v in result.get("votes", [])}
        ),
        2,
    )
    saved_s = round(max(0.0, (specialist_sum - specialist_wall) + (jury_sum - jury_wall)), 2)

    result["total_duration_s"] = total_s
    result["parallel_saved_s"] = saved_s
    return result
