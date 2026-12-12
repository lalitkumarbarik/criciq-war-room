# CricIQ War Room — Multi-Agent Cricket Analytics & Match Intelligence

A production-ready Streamlit + LangGraph multi-agent system powered by **Groq (`openai/gpt-oss-120b`)** for Cricket Analytics, Live Match Intelligence & Strategic Decision-Making.

## Multi-Agent Architecture

CricIQ War Room combines three multi-agent patterns:

1. **Tactical Router** (`json_schema` strict constrained decoding): Classifies coach/analyst queries into `live_chase_defense`, `pre_match_xi`, or `player_matchup`.
2. **Strategy Orchestrator + 3 Parallel Tool-Equipped Specialists (`Send()`)**:
   - **Pitch, Venue & Weather Analyst** (`lookup_venue`, `dew_par`)
   - **Matchup & Sabermetrics Agent** (`player_splits`, `matchup_edge`, `win_prob`)
   - **Risk & Constraint Auditor** (`audit_quotas`, `collapse_risk`)
3. **Head Coach Synthesizer + 3-Reviewer Parallel Jury (Majority Vote Maker-Checker)**:
   - Three independent reviewers check **Stat & Data Accuracy**, **Cricket Laws & Quotas**, and **Tactical Realism & Plan B** in parallel.
   - Requires a **>= 2/3 majority PASS** or loops back to the Head Coach with targeted revision notes.

## Local Setup

```bash
uv sync
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# Edit .streamlit/secrets.toml and add your GROQ_API_KEY
uv run streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (`.streamlit/secrets.toml` is gitignored so your key stays safe).
2. Open [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository, branch `main`, and main file path `app.py`.
4. Open **Advanced settings -> Secrets** and paste:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_groq_api_key"
   ```
5. Click **Deploy**.
