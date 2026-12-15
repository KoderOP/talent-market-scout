"""Graph nodes and routers. Nodes are plain functions state -> partial update,
so they can be unit-tested without LangGraph. `interrupt` is imported lazily."""
from __future__ import annotations

import json
import os
import re
from operator import add
from typing import Annotated, Any, TypedDict

from scout import adzuna, analysis, llm as llmmod
from scout.schemas import (BatchSkills, ClarifyDecision, HiringRequest,
                           HiringOutlook, Insight, MarketBrief, Narrative,
                           Recommendations, RunNotes, SearchPlan)

MAX_CLARIFY_ROUNDS = 2
MAX_RETRIES = 2
MIN_RELEVANT = int(os.getenv("MIN_RELEVANT", "20"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "100"))
MAX_TOOL_ROUNDS = 4


class ScoutState(TypedDict, total=False):
    request: dict                    # HiringRequest as dict (Step 1)
    clarifications: list[dict]       # [{"question","answer"}] added on resume
    questions: list[str]             # pending questions for the pause
    clarify_rounds: int              # how many pauses so far (capped)
    request_clear: bool              # routing flag #1
    require_plan_approval: bool      # optional 2nd pause
    plan: dict                       # base SearchPlan
    active_plan: dict                # plan actually used (possibly broadened)
    retries: int                     # broaden-and-refetch count (cap 2)
    broaden: bool                    # routing flag #2
    total_available: int             # API-reported match count
    postings: list[dict]             # deduped, relevant postings
    n_fetched_raw: int
    batch_results: Annotated[list[dict], add]   # fan-in from parallel batches
    run_notes: Annotated[list[str], add]        # assumptions, warnings
    analysis: dict                   # computed demand/pay/skills + facts
    brief: dict                      # MarketBrief as dict
    markdown: str


def _req(state) -> HiringRequest:
    return HiringRequest(**state["request"])


def _qa_text(state) -> str:
    qa = state.get("clarifications") or []
    return "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in qa) or "(none)"

# --------------------------------------------------------------------- intake

def assess_request(state: ScoutState) -> dict:
    req = _req(state)
    rounds = state.get("clarify_rounds", 0)
    if not req.role.strip() or not req.location.strip():
        qs = ["What role are you hiring for?" if not req.role.strip() else "",
              "Which location (city, state or country)?" if not req.location.strip() else ""]
        qs = [q for q in qs if q]
        decision = ClarifyDecision(is_clear=False, questions=qs)
    else:
        try:
            decision = llmmod.structured(ClarifyDecision, [
                {"role": "system", "content":
                 "You triage hiring requests before a job-market search. Mark is_clear=false ONLY if "
                 "ambiguity would materially change the search (e.g. 'Engineer' = software/civil/"
                 "mechanical; 'Texas' = state vs one city; unknown country for a place name). "
                 "Ask at most 3 short, targeted questions. Do not ask about things already answered "
                 "or optional details. If a previous answer was vague, ask one sharper follow-up."},
                {"role": "user", "content": f"Request: {req.model_dump_json()}\nPrevious Q&A:\n{_qa_text(state)}"}])
        except Exception as e:
            return {"request_clear": True, "questions": [],
                    "run_notes": [f"Clarity check failed ({e}); proceeded with the request as written."]}
    if decision.is_clear:
        return {"request_clear": True, "questions": []}
    if rounds >= MAX_CLARIFY_ROUNDS:  # user stayed vague: stop asking, record it
        return {"request_clear": True, "questions": [],
                "run_notes": ["Request still ambiguous after "
                              f"{rounds} clarification rounds; proceeded with best-guess assumptions."]}
    return {"request_clear": False, "questions": decision.questions[:3]}


def route_clarify(state: ScoutState) -> str:
    return "plan_search" if state.get("request_clear") else "ask_user"


def ask_user(state: ScoutState) -> dict:
    """HUMAN-IN-THE-LOOP pause. On resume, interrupt() returns the answers and
    this node re-runs from the top, so nothing before the call has side effects."""
    from langgraph.types import interrupt
    questions = state["questions"]
    answer = interrupt({"type": "clarify", "questions": questions})
    if isinstance(answer, dict):
        answers = [str(answer.get(q, "")) for q in questions]
    elif isinstance(answer, (list, tuple)):
        answers = [str(a) for a in answer]
    else:
        answers = [str(answer)]
    answers += [""] * (len(questions) - len(answers))
    if len(answers) > len(questions):  # one free-text answer for several questions
        answers = [" ".join(answers)] + [""] * (len(questions) - 1)
    qa = [{"question": q, "answer": a.strip() or "(no answer)"} for q, a in zip(questions, answers)]
    return {"clarifications": (state.get("clarifications") or []) + qa,
            "clarify_rounds": state.get("clarify_rounds", 0) + 1}

# ----------------------------------------------------------------------- plan

def plan_search(state: ScoutState) -> dict:
    retries = state.get("retries", 0)
    if retries == 0:
        req = _req(state)
        try:
            plan = llmmod.structured(SearchPlan, [
                {"role": "system", "content":
                 "Draft a job-search plan. title_variants: 2-5 realistic job titles for the role "
                 "(include the plain title first). where: the place string for the API (city or region; "
                 "'' if whole country). country: Adzuna code (in, us, gb, ca, au, de, fr, nl, sg, ...). "
                 "Use the clarification answers. max_days_old=30, target_postings=100."},
                {"role": "user", "content": f"Request: {req.model_dump_json()}\nClarifications:\n{_qa_text(state)}"}])
        except Exception as e:  # deterministic fallback
            country = analysis.guess_country(req.location)
            plan = SearchPlan(title_variants=[req.role], where=req.location, country=country or "us")
            note = (f"Planner failed ({e}); used the raw request, country '{plan.country}' "
                    + ("guessed from the location." if country else
                       "assumed because the location could not be resolved: results may be for the wrong country."))
            return {"plan": plan.model_dump(), "active_plan": plan.model_dump(), "run_notes": [note]}
        plan.title_variants = (plan.title_variants or [req.role])[:6]
        if plan.country.lower() not in adzuna.COUNTRIES:
            plan.country = analysis.guess_country(req.location) or "us"
        return {"plan": plan.model_dump(), "active_plan": plan.model_dump()}
    # broaden deterministically so the behaviour is predictable and explainable
    base = dict(state["plan"])
    if retries == 1:
        base["max_days_old"] = 90
        note = "Too few relevant postings: widened date range to 90 days."
    else:
        base["max_days_old"] = 90
        base["where"] = ""
        note = "Still too few postings: widened location to the whole country (results are not city-specific)."
    return {"active_plan": base, "run_notes": [note]}


def plan_review(state: ScoutState) -> dict:
    """Optional 2nd pause: user approves or edits the plan before fetching."""
    if not state.get("require_plan_approval") or state.get("retries", 0) > 0:
        return {}
    from langgraph.types import interrupt
    resp = interrupt({"type": "approve_plan", "plan": state["active_plan"]})
    if isinstance(resp, dict):  # edits, validated through the schema
        try:
            merged = SearchPlan(**{**state["active_plan"], **resp}).model_dump()
            return {"plan": merged, "active_plan": merged,
                    "run_notes": ["User edited the search plan before fetching."]}
        except Exception:
            return {"run_notes": ["Plan edits were invalid and ignored."]}
    return {}

# ---------------------------------------------------------------------- fetch

def _tool_llm():
    from scout.tools import search_jobs
    return llmmod.get_llm().bind_tools([search_jobs])


def fetch_postings(state: ScoutState) -> dict:
    """Tool calling: the model decides which searches to run. Raw postings are
    kept in state; the model only sees a compact summary of each result."""
    plan = state["active_plan"]
    msgs: list[Any] = [
        {"role": "system", "content":
         "You fetch job postings using the search_jobs tool. Run one search per title variant "
         "(you may skip near-duplicates). Use exactly the where/country/max_days_old from the plan. "
         "Stop when you have run the searches; do not write analysis."},
        {"role": "user", "content": f"Plan: {json.dumps(plan)}"}]
    collected, notes, total, calls = list(state.get("postings") or []), [], None, 0
    try:
        llm = _tool_llm()
        for _ in range(MAX_TOOL_ROUNDS):
            resp = llm.invoke(msgs)
            tcs = getattr(resp, "tool_calls", None) or []
            if not tcs:
                break
            msgs.append(resp)
            for tc in tcs:
                args = {**tc["args"]}
                args.setdefault("country", plan["country"])
                res = adzuna.search(args.get("what", ""), args.get("where", plan["where"]),
                                    args["country"], int(args.get("max_days_old", plan["max_days_old"])),
                                    min(int(args.get("max_results", plan["target_postings"])), 200))
                calls += 1
                collected += res["postings"]
                total = max(total or 0, res["total"] or 0) or total
                if res["error"]:
                    notes.append(f"Jobs API issue for '{args.get('what')}': {res['error']}")
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(
                    {"returned": len(res["postings"]), "total_matching": res["total"], "error": res["error"]})})
    except Exception as e:
        notes.append(f"Tool-calling loop failed: {e}")
    if calls == 0:  # model made no usable calls: deterministic fallback
        notes.append("Model made no tool calls; ran the planned searches directly.")
        for v in plan["title_variants"][:3]:
            res = adzuna.search(v, plan["where"], plan["country"], plan["max_days_old"], plan["target_postings"])
            collected += res["postings"]
            total = max(total or 0, res["total"] or 0) or total
            if res["error"]:
                notes.append(f"Jobs API issue for '{v}': {res['error']}")
    raw = len(collected)
    uniq = analysis.dedupe(collected)
    base_variants = state["plan"]["title_variants"]
    relevant = [p for p in uniq if analysis.is_relevant(p["title"], base_variants)]
    out: dict = {"postings": relevant, "n_fetched_raw": raw, "run_notes": notes,
                 "total_available": total or state.get("total_available") or len(relevant)}
    retries = state.get("retries", 0)
    if len(relevant) < MIN_RELEVANT and retries < MAX_RETRIES:
        out.update(broaden=True, retries=retries + 1)
    else:
        out["broaden"] = False
        if len(relevant) < MIN_RELEVANT:
            out["run_notes"] = notes + [f"Only {len(relevant)} relevant postings after {retries} "
                                        "broadening attempt(s); findings are thin."]
    return out


def route_after_fetch(state: ScoutState):
    """Routing decision #2 (+ fan-out). Returns a node name or Send objects."""
    if state.get("broaden"):
        return "plan_search"
    posts = state.get("postings") or []
    if not posts:
        return "write_brief"
    from langgraph.types import Send
    batches = [posts[i:i + BATCH_SIZE] for i in range(0, len(posts), BATCH_SIZE)]
    return [Send("analyse_batch", {"batch": b, "batch_idx": i}) for i, b in enumerate(batches)]

# -------------------------------------------------------------------- analyse

def analyse_batch(state: dict) -> dict:
    batch, idx = state["batch"], state["batch_idx"]
    payload = [{"id": p["id"], "title": p["title"], "text": p["description"]} for p in batch]
    try:
        res = llmmod.structured(BatchSkills, [
            {"role": "system", "content":
             "For each job posting extract the concrete skills, tools, technologies and certifications "
             "it asks for (not soft-skill fluff or benefits). Short canonical names, max 12 per posting. "
             "Return one item per posting id given; use [] if the text names none. Never invent skills."},
            {"role": "user", "content": json.dumps(payload)}])
        ids = {p["id"] for p in batch}
        items = [{"posting_id": i.posting_id, "skills": i.skills} for i in res.items if i.posting_id in ids]
        notes = [] if len(items) == len(batch) else [
            f"Batch {idx}: skills extracted for {len(items)}/{len(batch)} postings."]
        return {"batch_results": items, "run_notes": notes}
    except Exception as e:
        return {"batch_results": [], "run_notes": [f"Batch {idx} analysis failed ({e}); excluded from skills."]}


def merge_analysis(state: ScoutState) -> dict:
    posts = state["postings"]
    plan = state["active_plan"]
    currency = analysis.CURRENCY.get(plan["country"].lower(), "USD")
    per = {r["posting_id"]: r["skills"] for r in state.get("batch_results") or []}
    dem = analysis.demand(posts, state.get("total_available"))
    comp = analysis.compensation(posts, currency)
    skills = analysis.skill_counts(per)
    n_sk = len(per)
    facts = [{"id": "demand", "n": len(posts), "n_sample": len(posts), "data": dem},
             {"id": "pay", "n": comp["n_disclosed"], "n_sample": len(posts), "data": comp}]
    for i, (s, c) in enumerate(skills[:6]):
        facts.append({"id": f"skill_{i}", "n": c, "n_sample": n_sk,
                      "data": {"skill": s, "postings": c, "of": n_sk}})
    spp = sum(len({analysis.normalise_skill(x) for x in v}) for v in per.values()) / n_sk if n_sk else 0
    return {"analysis": {"demand": dem, "compensation": comp, "skills": skills[:15],
                         "n_skill_sample": n_sk, "skills_per_posting": spp, "facts": facts}}

# ---------------------------------------------------------------------- brief

def _fmt(n: float, cur: str) -> str:
    return f"{cur} {n:,.0f}"


def _numbers_ok(text: str, facts: list[dict]) -> bool:
    """Every number the LLM wrote must exist in the computed facts."""
    blob = json.dumps(facts, default=str)
    allowed = set()
    for m in re.findall(r"\d[\d,]*\.?\d*", blob):
        try:
            v = float(m.replace(",", ""))
            allowed |= {round(v, 1), round(v), round(v * 100), round(v / 1000), round(v / 100000, 1), round(v / 100000)}
        except ValueError:
            pass
    for m in re.findall(r"\d[\d,]*\.?\d*", text):
        try:
            v = float(m.replace(",", ""))
        except ValueError:
            continue
        if v < 10 and float(v).is_integer():   # small ordinals like "top 3" are fine
            continue
        if not ({round(v, 1), round(v)} & allowed):
            return False
    return True


def _template_narrative(req: HiringRequest, facts: list[dict], plan: dict) -> Narrative:
    d, pay = facts[0]["data"], facts[1]["data"]
    parts = [f"{d['n_relevant']} relevant postings found for {req.role} in {req.location}"]
    if pay.get("median"):
        parts.append(f"median advertised pay {_fmt(pay['median'], pay['currency'])}/year")
    ins = [{"fact_id": "demand", "text": f"{d['n_relevant']} relevant postings from {d['n_employers']} employers."}]
    if pay.get("median"):
        ins.append({"fact_id": "pay", "text": f"Median advertised annual pay is {_fmt(pay['median'], pay['currency'])} "
                    f"({pay['n_disclosed']} postings disclose pay)."})
    for f in facts[2:5]:
        ins.append({"fact_id": f["id"], "text": f"{f['data']['skill']} is requested in {f['n']} of {f['n_sample']} postings."})
    return Narrative(summary="; ".join(parts) + ".", insights=ins,
                     recommended_title=plan["title_variants"][0])


def write_brief(state: ScoutState) -> dict:
    req, plan = _req(state), state.get("active_plan") or {"title_variants": [state["request"]["role"]]}
    an = state.get("analysis")
    notes = list(state.get("run_notes") or [])
    qa = state.get("clarifications") or []
    if not an:  # no postings at all
        brief = MarketBrief(
            role=req.role, location=req.location,
            summary=f"No relevant postings were found for {req.role} in {req.location}; no market conclusions can be drawn.",
            insights=[Insight(text="No postings matched, even after broadening.", confidence="Low", postings_behind=0)],
            recommendations=Recommendations(job_title=plan["title_variants"][0], salary_band=None, lead_skills=[]),
            hiring_outlook=HiringOutlook(rating="Competitive", reason="Insufficient data to assess; neutral default. Check the title/location or API access."),
            run_notes=RunNotes(questions_and_answers=qa, postings_fetched=state.get("n_fetched_raw", 0),
                               postings_analysed=0, retries_used=state.get("retries", 0), assumptions=notes))
        return {"brief": brief.model_dump(), "markdown": render_markdown(brief)}

    facts = an["facts"]
    by_id = {f["id"]: f for f in facts}
    try:
        nar = llmmod.structured(Narrative, [
            {"role": "system", "content":
             "You write a talent-market brief for a customer success manager. Use ONLY the facts given; "
             "every number you write must appear in them. summary: 2-3 sentences. insights: 3-6 items, each "
             "tied to one fact_id from the list, one sentence, no new numbers. recommended_title: one "
             "job title that fits the postings. No hedging filler."},
            {"role": "user", "content": json.dumps({"request": req.model_dump(), "facts": facts, "title_variants": plan["title_variants"]}, default=str)}])
        if not _numbers_ok(nar.summary + " " + " ".join(i.text for i in nar.insights), facts):
            notes.append("LLM narrative contained numbers not in the computed facts; replaced with template text.")
            nar = _template_narrative(req, facts, plan)
    except Exception as e:
        notes.append(f"Narrative generation failed ({e}); used template text.")
        nar = _template_narrative(req, facts, plan)

    insights = []
    for i in nar.insights:
        f = by_id.get(i.fact_id)
        if f:  # confidence and n come from code, never from the LLM
            insights.append(Insight(text=i.text, confidence=analysis.confidence(f["n"], f["n_sample"]), postings_behind=f["n"]))
    comp, dem = an["compensation"], an["demand"]
    band = (f"{_fmt(comp['p25'], comp['currency'])} - {_fmt(comp['p75'], comp['currency'])} per year "
            f"(median {_fmt(comp['median'], comp['currency'])}; based on {comp['n_disclosed']} of {comp['n_total']} postings)"
            if comp.get("median") else None)
    rating, reason = analysis.outlook(dem, an["skills_per_posting"])
    if dem["n_relevant"] < 10:
        reason += f"; low evidence: only {dem['n_relevant']} postings"
    brief = MarketBrief(
        role=req.role, location=req.location, summary=nar.summary, insights=insights,
        recommendations=Recommendations(job_title=nar.recommended_title, salary_band=band,
                                        lead_skills=[s for s, _ in an["skills"][:6]]),
        hiring_outlook=HiringOutlook(rating=rating, reason=reason),
        run_notes=RunNotes(questions_and_answers=qa, postings_fetched=state.get("n_fetched_raw", 0),
                           postings_analysed=dem["n_relevant"], retries_used=state.get("retries", 0),
                           assumptions=notes + _pay_notes(comp)))
    return {"brief": brief.model_dump(), "markdown": render_markdown(brief)}


def _pay_notes(comp: dict) -> list[str]:
    n = []
    if comp.get("excluded"):
        n.append("Pay excluded from stats: " + ", ".join(f"{k}={v}" for k, v in comp["excluded"].items())
                 + " (predicted = API estimate, not employer-stated).")
    if comp.get("outliers_dropped"):
        n.append(f"{comp['outliers_dropped']} salary outlier(s) dropped.")
    if comp.get("n_disclosed") == 0:
        n.append("No postings disclosed usable pay; no salary band given.")
    return n


def render_markdown(b: MarketBrief) -> str:
    L = [f"# Talent Market Brief: {b.role}, {b.location}", "", "## Summary", b.summary, "", "## Insights"]
    L += [f"- **[{i.confidence}]** {i.text} _(n={i.postings_behind})_" for i in b.insights]
    r = b.recommendations
    L += ["", "## Recommendations", f"- **Suggested title:** {r.job_title}",
          f"- **Salary band:** {r.salary_band or 'Not enough disclosed pay data'}",
          f"- **Lead the JD with:** {', '.join(r.lead_skills) or 'n/a'}", "",
          "## Hiring outlook", f"**{b.hiring_outlook.rating}**: {b.hiring_outlook.reason}", "", "## Run notes"]
    n = b.run_notes
    for qa in n.questions_and_answers:
        L.append(f"- Asked: {qa['question']} → {qa['answer']}")
    L += [f"- Postings fetched (raw): {n.postings_fetched}; analysed (unique, relevant): {n.postings_analysed}",
          f"- Broadening retries used: {n.retries_used}"] + [f"- {a}" for a in n.assumptions]
    return "\n".join(L) + "\n"
