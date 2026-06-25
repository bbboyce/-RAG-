from typing import Any, Dict, List
from typing_extensions import TypedDict

class GraphState(TypedDict):
    question:str
    doucment: List[str]
    generation: str
    web_search: str
    