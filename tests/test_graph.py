"""Real LangGraph tests: pause on an ambiguous request, resume on the same
thread with Command(resume=...). Skipped automatically when langgraph is not
installed. Uses a fake LLM and fake jobs API (no keys needed)."""
import pytest

pytest.importorskip("langgraph")

from langgraph.types import Command  # noqa: E402

from scout import adzuna, llm as llmmod, nodes  # noqa: E402
from scout.graph import build_graph  # noqa: E402
from scout.schemas import BatchSkills, ClarifyDecision, Narrative, PostingSkills, SearchPlan  # noqa: E402
from tests.test_nodes import FakeLLM, mk_postings  # noqa: E402


def _setup(monkeypatch, clear):
    f = FakeLLM({})
    monkeypatch.setattr(llmmod, "get_llm", lambda fallback=False: f)
    monkeypatch.setattr(nodes, "_tool_llm", lambda: f)
    seq = iter([ClarifyDecision(is_clear=False, questions=["Which field?"]), ClarifyDecision(is_clear=True)])
    f.script[ClarifyDecision] = (lambda m: ClarifyDecision(is_clear=True)) if clear else (lambda m: next(seq))
    f.script[SearchPlan] = SearchPlan(title_variants=["Data Analyst"], where="X", country="in")
    f.script[BatchSkills] = lambda m: BatchSkills(items=[
        PostingSkills(posting_id=d["id"], skills=["SQL"]) for d in __import__("json").loads(m[-1]["content"])])
    f.script[Narrative] = Narrative(summary="Fine.", recommended_title="DA", insights=[{"fact_id": "demand", "text": "ok"}])
    monkeypatch.setattr(adzuna, "search", lambda *a, **k: {"postings": mk_postings(60), "total": 60, "error": None})


def test_clear_runs_straight_through(monkeypatch):
    _setup(monkeypatch, clear=True)
    g, cfg = build_graph(), {"configurable": {"thread_id": "t1"}}
    out = g.invoke({"request": {"role": "Data Analyst", "location": "Bangalore"}}, cfg)
    assert "__interrupt__" not in out and out["brief"]["run_notes"]["questions_and_answers"] == []


def test_ambiguous_pauses_then_resumes_same_thread(monkeypatch):
    _setup(monkeypatch, clear=False)
    g, cfg = build_graph(), {"configurable": {"thread_id": "t2"}}
    out = g.invoke({"request": {"role": "Engineer", "location": "Texas"}}, cfg)
    assert out["__interrupt__"][0].value["questions"] == ["Which field?"]
    out = g.invoke(Command(resume=["Software"]), cfg)
    assert "__interrupt__" not in out
    assert out["brief"]["run_notes"]["questions_and_answers"][0]["answer"] == "Software"
