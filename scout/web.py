"""Zero-dependency web UI (stdlib http.server) over the same graph as the CLI.

  python -m scout.web            # then open http://127.0.0.1:8000

POST /api/run     {role, location, seniority?, approve_plan?}
POST /api/resume  {thread_id, answers:[...]}  or  {thread_id, edits:{...}}  or {thread_id, approve:true}
Both return {thread_id, status: question|plan|done|error, ...}.
The graph pauses via interrupt(); each thread_id is one paused/finished run."""
import argparse
import json
import pathlib
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

INDEX = pathlib.Path(__file__).parent / "web_static" / "index.html"


def resume_input(value):
    from langgraph.types import Command
    return Command(resume=value)


def interpret(result: dict) -> dict:
    pend = result.get("__interrupt__")
    if pend:
        p = pend[0].value
        if p["type"] == "clarify":
            return {"status": "question", "questions": p["questions"]}
        return {"status": "plan", "plan": p["plan"]}
    return {"status": "done", "brief": result["brief"], "markdown": result["markdown"]}


def make_handler(graph):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj, ctype="application/json"):
            body = obj.encode() if isinstance(obj, str) else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, INDEX.read_text(encoding="utf-8"), "text/html")
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/run":
                    role, loc = str(data.get("role", "")).strip(), str(data.get("location", "")).strip()
                    if not role or not loc:
                        return self._send(400, {"status": "error", "error": "Role and location are required."})
                    tid = str(uuid.uuid4())
                    inp = {"request": {"role": role, "location": loc,
                                       "seniority": (data.get("seniority") or None)},
                           "require_plan_approval": bool(data.get("approve_plan"))}
                elif self.path == "/api/resume":
                    tid = str(data.get("thread_id", ""))
                    if not tid:
                        return self._send(400, {"status": "error", "error": "thread_id required"})
                    if "answers" in data:
                        val = [str(a) for a in data["answers"]]
                    elif isinstance(data.get("edits"), dict):
                        val = data["edits"]
                    else:
                        val = True
                    inp = resume_input(val)
                else:
                    return self._send(404, {"error": "not found"})
                result = graph.invoke(inp, {"configurable": {"thread_id": tid}})
                self._send(200, {"thread_id": tid, **interpret(result)})
            except Exception as e:  # never kill the server on one bad run
                self._send(500, {"status": "error", "error": f"{type(e).__name__}: {e}"[:400]})
    return H


def main():
    from scout.graph import build_graph
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(build_graph()))
    print(f"Talent Market Scout UI: http://127.0.0.1:{a.port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
