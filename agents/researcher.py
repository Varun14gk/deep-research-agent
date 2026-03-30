# searches web via Tavily for each sub-question 
from tavily import TavilyClient 
from agents.state import ResearchState 
from config.settings import get_settings 
import logging 

logger = logging.getLogger(__name__) 


def _search_single(client: TavilyClient, question: str, settings) -> dict: 
    """Search web for a single sub-question.""" 
    try: 
        response = client.search( 
            query=question, 
            search_depth=settings.tavily_search_depth, 
            max_results=settings.tavily_max_results, 
        ) 
        results = [ 
            { 
                'title': r.get('title', ''), 
                'url': r.get('url', ''), 
                'content': r.get('content', '')[:600], 
                'score': r.get('score', 0), 
            } 
            for r in response.get('results', []) 
        ] 
        logger.info(f'[Researcher] Found {len(results)} results for: {question[:60]}') 
        return {'question': question, 'results': results, 'error': None} 
    except Exception as e: 
        logger.error(f'[Researcher] Search failed for: {question}: {e}') 
        return {'question': question, 'results': [], 'error': str(e)} 


def researcher_node(state: ResearchState) -> dict: 
    """ 
    LangGraph node — Researcher Agent. 
    Searches web for each sub-question. 
    Handles retry_questions if Critic flagged them. 
    """ 
    settings = get_settings() 
    client = TavilyClient(api_key=settings.tavily_api_key) 

    # On retry, search only the flagged questions 
    questions = state.get('retry_questions') or state['sub_questions'] 
    logger.info(f'[Researcher] Searching {len(questions)} question(s)...') 

    raw_results = [_search_single(client, q, settings) for q in questions] 

    # Merge with existing results on retry 
    existing = state.get('raw_results', []) 
    if state.get('retry_questions'): 
        raw_results = existing + raw_results 

    return {'raw_results': raw_results, 'retry_questions': []}