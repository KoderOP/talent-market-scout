"""Graph wiring. Requires langgraph."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from scout import nodes
from scout.nodes import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    g.add_node("assess_request", nodes.assess_request)
    g.add_node("ask_user", nodes.ask_user)            # pause #1 (interrupt)
    g.add_node("plan_search", nodes.plan_search)
    g.add_node("plan_review", nodes.plan_review)      # optional pause #2
    g.add_node("fetch_postings", nodes.fetch_postings)
    g.add_node("analyse_batch", nodes.analyse_batch)  # fanned out with Send
    g.add_node("merge_analysis", nodes.merge_analysis)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "assess_request")
    g.add_conditional_edges("assess_request", nodes.route_clarify,
                            {"ask_user": "ask_user", "plan_search": "plan_search"})
    g.add_edge("ask_user", "assess_request")          # re-check after answers
    g.add_edge("plan_search", "plan_review")
    g.add_edge("plan_review", "fetch_postings")
    # returns "plan_search" (broaden), "write_brief" (nothing found) or [Send,...]
    g.add_conditional_edges("fetch_postings", nodes.route_after_fetch,
                            ["plan_search", "write_brief", "analyse_batch"])
    g.add_edge("analyse_batch", "merge_analysis")
    g.add_edge("merge_analysis", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
