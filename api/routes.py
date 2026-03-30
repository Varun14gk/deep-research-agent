# API route handlers 
from fastapi import APIRouter, HTTPException 
from api.models import ResearchRequest, ResearchResponse, HealthResponse 
from graph.research_graph import get_graph 
from config.settings import get_settings 
import logging 

router = APIRouter() 
logger = logging.getLogger(__name__) 


@router.get('/health', response_model=HealthResponse) 
def health(): 
    s = get_settings() 
    return HealthResponse(status='ok', provider=s.llm_provider, model=s.llm_model) 


@router.post('/research', response_model=ResearchResponse) 
def run_research(request: ResearchRequest): 
    """ 
    Run the full 4-agent research pipeline. 
    Returns structured markdown report. 
    """ 
    try: 
        logger.info(f'Starting research: {request.question}') 
        graph = get_graph() 
        result = graph.invoke({'question': request.question}) 
        s = get_settings() 
        return ResearchResponse( 
            question=request.question, 
            report=result['final_report'], 
            report_path=result.get('report_path'), 
            provider=s.llm_provider, 
            model=s.llm_model, 
        ) 
    except Exception as e: 
        logger.error(f'Research failed: {e}') 
        raise HTTPException(status_code=500, detail=str(e)) 