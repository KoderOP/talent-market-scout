"""CLI runner that handles the pause/resume loop.

  python -m scout.cli --role "Data Analyst" --location "Bangalore"
  python -m scout.cli --role Engineer --location Texas --answers "software;Texas, whole state"
  python -m scout.cli ... --approve-plan --out samples/run1
"""
import argparse
import json
import pathlib
import uuid

from langgraph.types import Command

from scout.graph import build_graph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", required=True)
    ap.add_argument("--location", required=True)
    ap.add_argument("--seniority"); ap.add_argument("--work-mode"); ap.add_argument("--currency")
    ap.add_argument("--approve-plan", action="store_true", help="pause to approve the search plan")
    ap.add_argument("--answers", help="non-interactive answers to clarifying questions, ';'-separated")
    ap.add_argument("--out", help="directory to write brief.json/brief.md/questions.json")
    a = ap.parse_args()

    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}   # resume key
    state = {"request": {"role": a.role, "location": a.location, "seniority": a.seniority,
                         "work_mode": a.work_mode, "currency": a.currency},
             "require_plan_approval": a.approve_plan}
    canned = iter((a.answers or "").split(";")) if a.answers else None
    asked, inp = [], state
    while True:
        result = graph.invoke(inp, cfg)
        pending = result.get("__interrupt__")
        if not pending:
            break
        payload = pending[0].value
        if payload["type"] == "clarify":
            print("\nI need a few details:")
            answers = []
            for q in payload["questions"]:
                print(" -", q)
                ans = next(canned, "") if canned else input("   > ")
                print("   >", ans) if canned else None
                answers.append(ans)
                asked.append({"question": q, "answer": ans})
            inp = Command(resume=answers)
        else:  # approve_plan
            print("\nProposed plan:", json.dumps(payload["plan"], indent=2))
            ans = "" if canned else input("Press Enter to approve, or paste JSON edits: ").strip()
            inp = Command(resume=json.loads(ans) if ans else True)

    print("\n" + result["markdown"])
    if a.out:
        d = pathlib.Path(a.out); d.mkdir(parents=True, exist_ok=True)
        (d / "brief.json").write_text(json.dumps(result["brief"], indent=2))
        (d / "brief.md").write_text(result["markdown"])
        (d / "questions.json").write_text(json.dumps(asked, indent=2))


if __name__ == "__main__":
    main()
