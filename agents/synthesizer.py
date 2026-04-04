# writes final structured markdown report 
from langchain_core.prompts import ChatPromptTemplate
from core.llm_factory import get_llm 
from agents.state import ResearchState 
from config.settings import get_settings 
import logging, os, datetime 

logger = logging.getLogger(__name__) 

SYNTHESIZER_PROMPT = ChatPromptTemplate.from_messages([ 
    ('system', """You are an expert research report writer. 
Write a comprehensive, well-structured research report. 

Format requirements: 
# [Report Title] 

## Executive Summary 
[2-3 sentence overview] 

## Key Findings 
[Structured findings with sub-sections] 

## Analysis 
[Deeper analysis and implications] 

## Conclusion 
[Summary and recommendations] 

## Sources 
[Note: Web sources retrieved via Tavily search] 

Use markdown formatting. Be thorough but concise."""), 
    ('human', 'Original question: {question}\n\nResearch summaries:\n{summaries}'), 
]) 


def synthesizer_node(state: ResearchState) -> dict: 
    """ 
    LangGraph node — Synthesizer Agent. 
    Writes the final research report. 
    Saves to reports/ folder. 
    """ 
    settings = get_settings() 
    logger.info('[Synthesizer] Writing final report...') 

    llm = get_llm() 
    chain = SYNTHESIZER_PROMPT | llm 

    combined_summaries = '\n\n---\n\n'.join(state['critiqued_summaries']) 

    response = chain.invoke({ 
        'question': state['question'], 
        'summaries': combined_summaries, 
    }) 

    report = response.content 

    # Save report to file 
    os.makedirs(settings.reports_path, exist_ok=True) 
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S') 
    safe_name = state['question'][:40].replace(' ', '_').replace('/', '-') 
    filename = f'{timestamp}_{safe_name}.md' 
    report_path = os.path.join(settings.reports_path, filename) 

    with open(report_path, 'w', encoding='utf-8') as f: 
        f.write(f'# Research Report\n\n') 
        f.write(f'**Question:** {state["question"]}\n\n') 
        f.write(f'**Generated:** {datetime.datetime.now().isoformat()}\n\n') 
        f.write('---\n\n') 
        f.write(report) 

    logger.info(f'[Synthesizer] Report saved: {report_path}') 
    return {'final_report': report, 'report_path': report_path}