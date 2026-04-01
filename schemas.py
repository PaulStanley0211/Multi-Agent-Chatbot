from typing import List, Tuple
from typing_extensions import TypedDict


class AgentState(TypedDict):
    question: str
    route: str
    context: str
    answer: str
    agent_used: str
    api_key: str
    chat_history: List[Tuple[str, str]]
