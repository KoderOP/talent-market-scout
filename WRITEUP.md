# Write-up: Talent Market Scout Agent

## Architecture
A LangGraph `StateGraph` over a typed `ScoutState`: request, clarifications, plan, deduped relevant postings, fan-in `batch_results`, computed analysis, brief. Nodes are plain functions returning partial updates, so they are unit-testable without the framework. Routing is in the graph: `route_clarify` (ask or skip) and `route_after_fetch` (broaden at most twice, fan out, or write a brief with no data). I split work by who is trustworthy at what: the LLM plans, calls the jobs tool, extracts skills per posting and words the narrative; Python computes every figure (medians, quartiles, counts, disclosure rate, recency) and assigns confidence tags. A guard replaces any LLM narrative containing numbers absent from the computed facts. Batches are fanned out with `Send` and merged by an `add` reducer.

## Human-in-the-loop
`assess_request` decides if the request is ambiguous (structured `ClarifyDecision`, max 3 questions). If so `ask_user` calls `interrupt()`; the checkpointer (`MemorySaver`) persists state under a `thread_id`; the caller resumes with `Command(resume=answers)`. Because LangGraph re-runs the interrupted node from its start on resume, `ask_user` has no side effects before the `interrupt()` call. After resume the flow returns to `assess_request`, so a vague answer can trigger one sharper follow-up; after 2 rounds the agent proceeds and records the assumption. An optional second pause lets the user approve or edit the search plan.

## Failure modes (honest)
* **Not verified against the real stack in the environment where I built it.** LangGraph/LangChain could not be installed there. The node logic, analysis, routing functions and the Adzuna client's retry behaviour are tested (27 tests, fake LLM and fake API). The graph wiring (`graph.py`), `interrupt`/`Command` flow, `Send` fan-out, the CLI, and real LLM/Adzuna behaviour are written to the documented APIs but were **not executed**. `tests/test_graph.py` is the check to run first. The `samples/` runs must be generated with real keys.
* Dedupe over-merges same-employer openings; title relevance is crude.
* Outlook is a heuristic on demand proxies, not a supply/demand model.
* Salary period inference is by magnitude, so unusual currencies or scales can be excluded or misread.
* Skill extraction quality depends on truncated descriptions and on the LLM; no gold-set evaluation yet.
* Adzuna's total match count is used for the outlook but can include loosely matching postings.

## What's next
Run and fix against the real stack, then record the two samples. Then: web UI that handles the pause, per-request caching of postings, a small labelled set to score relevance and skill extraction, better supply proxies for the outlook, LangGraph Store for currency preferences, and richer dedupe using description similarity.
