# shared state flowing through all agents 
from typing import TypedDict, Optional 
import operator 
from langgraph.graph.message import add_messages 

class ResearchState(TypedDict): 
    """ 
    Shared state object flowing through all agents. 

    Each agent reads what it needs and writes its output. 
    LangGraph merges partial updates automatically. 
    """ 
    # Input 
    question: str                          # Original research question 

    # Planner output 
    sub_questions: list[str]               # Decomposed sub-questions 

    # Researcher output 
    raw_results: list[dict]                # Web search results per sub-question 

    # Critic output 
    critiqued_summaries: list[str]         # Filtered, scored summaries 
    retry_questions: list[str]             # Sub-questions needing re-search 
    retry_count: int                       # Track retry attempts 

    # Synthesizer output 
    final_report: str                      # Complete markdown report 
    report_path: Optional[str]             # Path where report was saved 