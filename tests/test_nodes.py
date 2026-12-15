"""Node-level tests with a fake LLM and fake jobs API. LangGraph is NOT needed
(and the graph wiring itself is covered by tests/test_graph.py, skipped when
langgraph is absent)."""
import sys
import types
from types import SimpleNamespace

import pytest

from scout import adzuna, llm as llmmod, nodes
from scout.schemas import (BatchSkills, ClarifyDecision, Narrative, PostingSkills, SearchPlan)


class FakeLLM:
    """Scripted structured output per schema; optional tool-call script."""
    def __init__(self, script):
        self.script = script  # schema class -> object | callable(messages) | Exception
        self.tool_rounds = 0

    def with_structured_output(self, schema):
        outer = self

        class _R:
            def invoke(self, msgs):
                v = outer.script[schema]
                if isinstance(v, Exception):
                    raise v
                return v(msgs) if callable(v) else v
        return _R()

    def bind_tools(self, tools):
        return self

    def invoke(self, msgs):  # tool-calling round: one call, then stop
        self.tool_rounds += 1
        if self.tool_rounds == 1:
            return SimpleNamespace(tool_calls=[{"id": "t1", "name": "search_jobs", "args": {
                "what": "data analyst", "where": "Bangalore", "country": "in"}}])
        return SimpleNamespace(tool_calls=[])


def mk_postings(n, title="Data Analyst", prefix="a"):
    return [dict(id=f"{prefix}{i}", title=title, company=f"Co{i}", location="Bangalore",
                 salary_min=800000 + i * 1000 if i % 2 == 0 else None,
                 salary_max=900000 + i * 1000 if i % 2 == 0 else None, salary_is_predicted="0",
                 created="2026-12-10T00:00:00Z", description="SQL Postgres Python") for i in range(n)]


@pytest.fixture
def fake(monkeypatch):
    f = FakeLLM({})
    monkeypatch.setattr(llmmod, "get_llm", lambda fallback=False: f)
    monkeypatch.setattr(nodes, "_tool_llm", lambda: f)
    return f


def test_clear_request_skips_pause(fake):
    fake.script[ClarifyDecision] = ClarifyDecision(is_clear=True)
    out = nodes.assess_request({"request": {"role": "Data Analyst", "location": "Bangalore"}})
    assert out["request_clear"] and nodes.route_clarify(out) == "plan_search"


def test_ambiguous_request_routes_to_pause_max_3_questions(fake):
    fake.script[ClarifyDecision] = ClarifyDecision(is_clear=False, questions=["Which engineering field?", "State or city?"])
    out = nodes.assess_request({"request": {"role": "Engineer", "location": "Texas"}})
    assert nodes.route_clarify(out) == "ask_user" and len(out["questions"]) == 2


def test_empty_role_asks_without_calling_llm(fake):
    out = nodes.assess_request({"request": {"role": " ", "location": "Texas"}})
    assert not out["request_clear"] and "role" in out["questions"][0].lower()


def test_vague_answers_stop_after_cap(fake):
    fake.script[ClarifyDecision] = ClarifyDecision(is_clear=False, questions=["Which field?"])
    out = nodes.assess_request({"request": {"role": "Engineer", "location": "Texas"}, "clarify_rounds": 2})
    assert out["request_clear"] and "ambiguous" in out["run_notes"][0]


def test_llm_failure_in_clarity_check_does_not_crash(fake):
    fake.script[ClarifyDecision] = ValueError("bad json")
    out = nodes.assess_request({"request": {"role": "Data Analyst", "location": "Pune"}})
    assert out["request_clear"] and "failed" in out["run_notes"][0]


def _stub_interrupt(monkeypatch, value):
    mod = types.ModuleType("langgraph.types")
    mod.interrupt = lambda payload: value
    pkg = types.ModuleType("langgraph")
    monkeypatch.setitem(sys.modules, "langgraph", pkg)
    monkeypatch.setitem(sys.modules, "langgraph.types", mod)


def test_ask_user_merges_answers_into_state(monkeypatch):
    _stub_interrupt(monkeypatch, ["Software", "Whole state"])
    out = nodes.ask_user({"questions": ["Field?", "Scope?"], "clarifications": [], "clarify_rounds": 0})
    assert out["clarifications"][1] == {"question": "Scope?", "answer": "Whole state"}
    assert out["clarify_rounds"] == 1


def test_ask_user_single_freetext_and_blank(monkeypatch):
    _stub_interrupt(monkeypatch, "software, Texas statewide")
    out = nodes.ask_user({"questions": ["Field?", "Scope?"]})
    assert out["clarifications"][0]["answer"] == "software, Texas statewide"
    assert out["clarifications"][1]["answer"] == "(no answer)"


def test_plan_broadening_is_deterministic():
    st = {"retries": 1, "plan": SearchPlan(title_variants=["x"], where="Pune", country="in").model_dump()}
    assert nodes.plan_search(st)["active_plan"]["max_days_old"] == 90
    st["retries"] = 2
    assert nodes.plan_search(st)["active_plan"]["where"] == ""


def _plan_state(**kw):
    plan = SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country="in").model_dump()
    return {"plan": plan, "active_plan": plan, **kw}


def test_fetch_dedupes_filters_and_flags_broaden(fake, monkeypatch):
    raw = mk_postings(5) + mk_postings(5) + mk_postings(3, title="Chef", prefix="z")  # dupes + irrelevant
    monkeypatch.setattr(adzuna, "search", lambda *a, **k: {"postings": raw, "total": 13, "error": None})
    out = nodes.fetch_postings(_plan_state())
    assert len(out["postings"]) == 5 and out["n_fetched_raw"] == 13
    assert out["broaden"] is True and out["retries"] == 1


def test_fetch_stops_after_two_retries_and_says_so(fake, monkeypatch):
    monkeypatch.setattr(adzuna, "search", lambda *a, **k: {"postings": mk_postings(3), "total": 3, "error": None})
    out = nodes.fetch_postings(_plan_state(retries=2))
    assert out["broaden"] is False and any("thin" in n for n in out["run_notes"])


def test_fetch_survives_api_error_and_model_not_calling_tools(monkeypatch):
    class NoTools(FakeLLM):
        def invoke(self, msgs):
            return SimpleNamespace(tool_calls=[])
    f = NoTools({})
    monkeypatch.setattr(nodes, "_tool_llm", lambda: f)
    monkeypatch.setattr(adzuna, "search", lambda *a, **k: {"postings": [], "total": None, "error": "HTTP 429"})
    out = nodes.fetch_postings(_plan_state())
    assert out["postings"] == [] and any("429" in n for n in out["run_notes"])


def test_route_after_fetch_branches():
    assert nodes.route_after_fetch({"broaden": True}) == "plan_search"
    assert nodes.route_after_fetch({"broaden": False, "postings": []}) == "write_brief"


def test_adzuna_client_without_keys_returns_error_not_exception(monkeypatch):
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    assert adzuna.search("x", "y")["error"]


def test_adzuna_retries_on_429_then_succeeds(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "i"); monkeypatch.setenv("ADZUNA_APP_KEY", "k")
    monkeypatch.setattr(adzuna.time, "sleep", lambda s: None)
    calls = {"n": 0}

    class R:
        def __init__(s, code, js=None): s.status_code, s._js = code, js
        def raise_for_status(s): pass
        def json(s): return s._js

    def get(*a, **k):
        calls["n"] += 1
        return R(429) if calls["n"] == 1 else R(200, {"count": 1, "results": [
            {"id": 1, "title": "t", "company": {"display_name": "c"}, "location": {"display_name": "l"}}]})
    monkeypatch.setattr(adzuna.requests, "get", get)
    out = adzuna.search("x", "y", "in")
    assert len(out["postings"]) == 1 and out["error"] is None and calls["n"] == 2


def test_analyse_batch_failure_is_contained(fake):
    fake.script[BatchSkills] = RuntimeError("boom")
    out = nodes.analyse_batch({"batch": mk_postings(3), "batch_idx": 0})
    assert out["batch_results"] == [] and "failed" in out["run_notes"][0]


def test_full_pipeline_logic_clear_request(fake, monkeypatch):
    """Hand-driven node sequence (NOT the LangGraph graph) on a clear request."""
    posts = mk_postings(250)  # > 200 -> 3 batches of 100
    monkeypatch.setattr(adzuna, "search", lambda *a, **k: {"postings": posts, "total": 900, "error": None})
    fake.script[ClarifyDecision] = ClarifyDecision(is_clear=True)
    fake.script[SearchPlan] = SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country="in")
    fake.script[BatchSkills] = lambda msgs: BatchSkills(items=[
        PostingSkills(posting_id=d["id"], skills=["Postgres", "PostgreSQL", "Python"])
        for d in __import__("json").loads(msgs[-1]["content"])])
    fake.script[Narrative] = Narrative(
        summary="250 relevant postings found.", recommended_title="Data Analyst",
        insights=[{"fact_id": "demand", "text": "250 postings from 250 employers."},
                  {"fact_id": "skill_0", "text": "PostgreSQL is in 250 of 250 postings."},
                  {"fact_id": "bogus", "text": "dropped because fact id unknown"}])
    st = {"request": {"role": "Data Analyst", "location": "Bangalore"}}
    st.update(nodes.assess_request(st)); assert nodes.route_clarify(st) == "plan_search"
    st.update(nodes.plan_search(st))
    st.update(nodes.fetch_postings(st)); assert st["broaden"] is False and len(st["postings"]) == 250
    batches = [st["postings"][i:i + nodes.BATCH_SIZE] for i in range(0, 250, nodes.BATCH_SIZE)]
    assert len(batches) == 3
    st["batch_results"] = []
    for i, b in enumerate(batches):
        st["batch_results"] += nodes.analyse_batch({"batch": b, "batch_idx": i})["batch_results"]
    st.update(nodes.merge_analysis(st)); st.update(nodes.write_brief(st))
    b = st["brief"]
    assert b["hiring_outlook"]["rating"] in {"Favourable", "Competitive", "Hard to fill"}
    assert len(b["insights"]) == 2                              # unknown fact_id dropped
    assert all(i["confidence"] == "High" for i in b["insights"])  # 250/250
    assert b["recommendations"]["lead_skills"][0] in {"PostgreSQL", "Python"}
    assert "INR" in b["recommendations"]["salary_band"]
    sk = dict(st["analysis"]["skills"]); assert sk["PostgreSQL"] == 250   # merged variants, once per posting
    assert "# Talent Market Brief" in st["markdown"]


def test_hallucinated_numbers_trigger_template_fallback(fake, monkeypatch):
    posts = mk_postings(30)
    st = {"request": {"role": "Data Analyst", "location": "Bangalore"}, "postings": posts,
          "active_plan": _plan_state()["active_plan"], "total_available": 30,
          "batch_results": [{"posting_id": p["id"], "skills": ["SQL"]} for p in posts]}
    st.update(nodes.merge_analysis(st))
    fake.script[Narrative] = Narrative(summary="Market has 99999 postings.", recommended_title="DA",
                                       insights=[{"fact_id": "demand", "text": "ok"}])
    out = nodes.write_brief(st)
    assert "99999" not in out["brief"]["summary"]
    assert any("template" in a for a in out["brief"]["run_notes"]["assumptions"])


def test_narrative_failure_and_zero_postings_do_not_crash(fake):
    out = nodes.write_brief({"request": {"role": "Welder", "location": "Nowhere"}, "retries": 2, "run_notes": ["x"],
                             "active_plan": _plan_state()["active_plan"]})
    assert out["brief"]["hiring_outlook"]["rating"] == "Competitive"
    assert out["brief"]["insights"][0]["confidence"] == "Low"


def test_planner_failure_guesses_country_not_us(fake):
    fake.script[SearchPlan] = RuntimeError("boom")
    out = nodes.plan_search({"request": {"role": "Data Analyst", "location": "Bangalore"}})
    assert out["active_plan"]["country"] == "in"


def test_llm_factory_omits_temperature(monkeypatch):
    seen = {}
    cm = pytest.importorskip("langchain.chat_models")
    monkeypatch.setattr(cm, "init_chat_model", lambda name, **kw: seen.update(kw) or object())
    monkeypatch.delenv("LLM_TEMPERATURE", raising=False)
    llmmod.get_llm()
    assert "temperature" not in seen
