"""HTTP layer tested with a fake graph (no langgraph, keys or network)."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from scout import web


class FakeGraph:
    def __init__(self):
        self.calls = []

    def invoke(self, inp, cfg):
        self.calls.append((inp, cfg["configurable"]["thread_id"]))
        if isinstance(inp, dict) and inp["request"]["role"] == "Engineer":
            return {"__interrupt__": [SimpleNamespace(value={"type": "clarify", "questions": ["Which field?"]})]}
        if isinstance(inp, dict) and inp.get("require_plan_approval"):
            return {"__interrupt__": [SimpleNamespace(value={"type": "approve_plan", "plan": {"country": "in"}})]}
        if isinstance(inp, dict) and inp["request"]["role"] == "Boom":
            raise RuntimeError("kaboom")
        return {"brief": {"role": "x"}, "markdown": "# x"}


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(web, "resume_input", lambda v: ("RESUME", v))
    g = FakeGraph()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), web.make_handler(g))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}", g
    srv.shutdown()


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


def test_index_served(server):
    base, _ = server
    html = urllib.request.urlopen(base + "/").read().decode()
    assert "Talent" in html and "/api/run" in html


def test_clear_run_returns_done(server):
    base, _ = server
    code, d = post(base + "/api/run", {"role": "Data Analyst", "location": "Pune"})
    assert code == 200 and d["status"] == "done" and d["thread_id"]


def test_pause_then_resume_same_thread(server):
    base, g = server
    _, d = post(base + "/api/run", {"role": "Engineer", "location": "Texas"})
    assert d["status"] == "question" and d["questions"] == ["Which field?"]
    _, d2 = post(base + "/api/resume", {"thread_id": d["thread_id"], "answers": ["Software"]})
    assert d2["status"] == "done"
    assert g.calls[1] == (("RESUME", ["Software"]), d["thread_id"])


def test_plan_approval_pause_and_edit(server):
    base, g = server
    _, d = post(base + "/api/run", {"role": "Data Analyst", "location": "Pune", "approve_plan": True})
    assert d["status"] == "plan" and d["plan"]["country"] == "in"
    post(base + "/api/resume", {"thread_id": d["thread_id"], "edits": {"max_days_old": 7}})
    assert g.calls[1][0] == ("RESUME", {"max_days_old": 7})


def test_validation_and_errors_do_not_kill_server(server):
    base, _ = server
    assert post(base + "/api/run", {"role": "", "location": "x"})[0] == 400
    assert post(base + "/api/resume", {})[0] == 400
    code, d = post(base + "/api/run", {"role": "Boom", "location": "x"})
    assert code == 500 and "kaboom" in d["error"]
    assert post(base + "/api/run", {"role": "Data Analyst", "location": "x"})[0] == 200  # still alive
