from langgraph.graph import StateGraph, START, END

from schemas import AgentState
from agents import router_agent, rag_agent, general_agent


def _route(state: AgentState) -> str:
    return state["route"]


workflow = StateGraph(AgentState)

workflow.add_node("router", router_agent)
workflow.add_node("rag", rag_agent)
workflow.add_node("general", general_agent)

workflow.add_edge(START, "router")
workflow.add_conditional_edges("router", _route, {"rag": "rag", "general": "general"})
workflow.add_edge("rag", END)
workflow.add_edge("general", END)

graph = workflow.compile()
