from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from schemas import AgentState
from pdf_processor import get_vectorstore


def router_agent(state: AgentState) -> AgentState:
    vs = get_vectorstore()
    if vs is None:
        state["route"] = "general"
        return state

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=state["api_key"])
    messages = [
        SystemMessage(content=(
            "You are a routing assistant. "
            "Return only 'rag' if the user's question is related to the uploaded document, "
            "otherwise return 'general'. Do not return anything else."
        )),
        HumanMessage(content=state["question"]),
    ]
    response = llm.invoke(messages)
    route = response.content.strip().lower()
    state["route"] = route if route in ("rag", "general") else "general"
    return state


def rag_agent(state: AgentState) -> AgentState:
    vs = get_vectorstore()
    docs = vs.similarity_search(state["question"], k=4)
    context = "\n\n".join(doc.page_content for doc in docs)
    state["context"] = context

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=state["api_key"])
    messages = [
        SystemMessage(content=(
            "You are a helpful assistant. Answer the user's question using only the context below.\n\n"
            f"Context:\n{context}"
        )),
        HumanMessage(content=state["question"]),
    ]
    response = llm.invoke(messages)
    state["answer"] = response.content
    state["agent_used"] = "RAG Agent"
    return state


def general_agent(state: AgentState) -> AgentState:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7, openai_api_key=state["api_key"])

    history_messages = []
    for user_msg, bot_msg in state["chat_history"][-6:]:
        history_messages.append(HumanMessage(content=user_msg))
        history_messages.append(AIMessage(content=bot_msg))

    messages = [
        SystemMessage(content="You are a helpful general-purpose assistant."),
        *history_messages,
        HumanMessage(content=state["question"]),
    ]
    response = llm.invoke(messages)
    state["answer"] = response.content
    state["agent_used"] = "General Agent"
    return state
