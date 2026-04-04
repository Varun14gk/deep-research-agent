import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# LangGraph workflow — connects all 4 agents 
from langgraph.graph import StateGraph, END 
from agents.state import ResearchState 
from agents.planner import planner_node 
from agents.researcher import researcher_node 
from agents.critic import critic_node 
from agents.synthesizer import synthesizer_node 
from config.settings import get_settings 
import logging 

logger = logging.getLogger(__name__) 


def should_retry(state: ResearchState) -> str: 
    """ 
    Conditional edge function. 
    If Critic flagged questions AND retries remaining → go back to Researcher. 
    Otherwise → proceed to Synthesizer. 
    This is the self-correction loop — core agentic behavior. 
    """ 
    settings = get_settings() 
    has_retries = bool(state.get('retry_questions')) 
    under_limit = state.get('retry_count', 0) <= settings.max_research_retries 

    if has_retries and under_limit: 
        logger.info(f'[Graph] Retrying {len(state["retry_questions"])} question(s)...') 
        return 'researcher' 
    else: 
        logger.info('[Graph] Results approved — proceeding to synthesis') 
        return 'synthesizer' 


def build_research_graph() -> StateGraph: 
    """ 
    Builds and compiles the research workflow graph. 

    Flow: 
        planner → researcher → critic → [retry loop] → synthesizer → END 

    The retry loop: critic can route back to researcher 
    for low-quality results (up to max_research_retries times). 
    """ 
    graph = StateGraph(ResearchState) 

    # Register all agent nodes 
    graph.add_node('planner', planner_node) 
    graph.add_node('researcher', researcher_node) 
    graph.add_node('critic', critic_node) 
    graph.add_node('synthesizer', synthesizer_node) 

    # Define the flow 
    graph.set_entry_point('planner') 
    graph.add_edge('planner', 'researcher') 
    graph.add_edge('researcher', 'critic') 

    # Conditional edge — implements self-correction loop 
    graph.add_conditional_edges( 
        'critic', 
        should_retry, 
        {'researcher': 'researcher', 'synthesizer': 'synthesizer'}, 
    ) 

    graph.add_edge('synthesizer', END) 

    return graph.compile() 


# Singleton compiled graph 
_graph = None 

def get_graph(): 
    global _graph 
    if _graph is None: 
        _graph = build_research_graph() 
    return _graph 