# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request ("Data Analyst, Bangalore") into an evidence-backed market brief: demand, pay, skills and a hiring outlook, as JSON and Markdown.

## How it works

```
START -> assess_request --clear--> plan_search -> plan_review -> fetch_postings
              | unclear                 ^   (optional pause)          |
              v                         |                  too few?   |  enough?
          ask_user (interrupt) --back-->|                  (<=2x)     v
              ^ re-check                +---- broaden <------+   Send x N batches
                                                                  analyse_batch (parallel)
                                                                         v
                                                          merge_analysis -> write_brief -> END
```

* **State**: `ScoutState` (TypedDict) in `scout/nodes.py`, documented field by field. `batch_results` and `run_notes` use an `add` reducer so parallel `Send` branches merge safely.
* **Pause 1 (clarify)**: `ask_user` calls `interrupt({"type":"clarify","questions":[...]})`. The CLI collects answers and resumes with `Command(resume=answers)` on the same `thread_id` (`MemorySaver`). Answers are stored in state, then `assess_request` runs again. Capped at 2 rounds so a user who stays vague cannot loop the agent; it then proceeds with assumptions, recorded in Run notes.
* **Pause 2 (optional)**: `--approve-plan` pauses so you can approve or edit the search plan before fetching.
* **Routing decision 1**: `route_clarify`. **Routing decision 2**: `route_after_fetch` (broaden, fan out to batches, or go straight to the brief when nothing was found).
* **Tool calling**: `search_jobs` (`@tool`, Adzuna) is bound to the model in `fetch_postings`; the model decides the searches. The model sees only a compact summary of each result; raw postings go to state. If the model makes no tool calls, the node falls back to running the planned searches directly.
* **Numbers come from code, not the LLM**: dedupe, relevance filter, salary normalisation, medians/quartiles, skill counts (aliases merged, once per posting), recency and top employers are all in `scout/analysis.py`. The LLM extracts skills per posting, and writes the summary and insight wording. Confidence tags and posting counts are attached by code. If the LLM writes a number that is not in the computed facts, the narrative is replaced with template text.
* **Structured output**: every LLM call goes through `llm.structured()` with Pydantic schemas, 2 attempts on the primary model, then 2 on `LLM_FALLBACK_MODEL`.

### Confidence thresholds
High: at least 30 postings behind the claim AND at least 60% of the analysed sample. Medium: at least 10 postings. Low: fewer. Chosen so a claim must be both well-supported in absolute terms and representative of the sample.

### Hiring outlook
A demand-side heuristic scored 0-4: total matching postings >= 500, >= 50% posted in the last 14 days, >= 6 skills asked per posting, and many different employers (top 5 hold < 35%). 0-1 Favourable, 2 Competitive, 3-4 Hard to fill. See limitations.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # add ADZUNA_APP_ID/KEY (free at developer.adzuna.com) and an LLM key
```

## Run

```bash
python -m scout.cli --role "Data Analyst" --location "Bangalore" --out samples/clear_data_analyst_bangalore
python -m scout.cli --role "Engineer" --location "Texas" --out samples/ambiguous_engineer_texas   # asks questions
python -m scout.cli --role "Engineer" --location "Texas" --answers "software;whole state of Texas"  # non-interactive
```

## Web UI

```bash
python -m scout.web          # then open http://127.0.0.1:8000
```
Standard-library server, nothing extra to install. Same graph as the CLI: the page shows the clarifying questions, an optional plan-approval step (tick the box), then the rendered brief with confidence badges and run notes. Each run is one `thread_id`; the pause and resume happen over `/api/run` and `/api/resume`. It is a local demo server (single process, in-memory checkpointer), not a production deployment.

## Tests

```bash
pytest -q
```
`tests/test_nodes.py` and `tests/test_analysis.py` use a fake LLM and fake jobs API and need no keys or LangGraph. `tests/test_graph.py` runs the real graph pause/resume and is skipped when `langgraph` is not installed.

## Known limitations
* **Dedupe** is by id or (title, company, location). It also merges genuinely separate openings of the same title at one employer in one city, which undercounts volume.
* **Relevance** is token matching on titles: it misses unusual title phrasings and keeps junk like "Data Analyst Trainer".
* **Salary**: Adzuna's predicted salaries are treated as undisclosed. Numbers under 500 are treated as hourly; 500-15,000 are excluded as ambiguous rather than guessed. Pay is shown only in the country's currency, no conversion.
* **Hiring outlook** uses demand-side proxies only. No supply data (candidate counts) is available, so it is directional.
* Skills depend on description text, which Adzuna truncates (we use the first 600 characters).
* Country is inferred by the planner LLM and restricted to Adzuna's supported countries.
* The web UI is a local single-process demo; no auth, runs are lost on restart. No long-term memory store yet.
