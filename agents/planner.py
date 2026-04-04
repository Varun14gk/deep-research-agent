# decomposes question into sub-tasks 
from langchain_core.prompts import ChatPromptTemplate
from core.llm_factory import get_llm 
from agents.state import ResearchState 
from config.settings import get_settings 
import logging 

logger = logging.getLogger(__name__) 

PLANNER_PROMPT = ChatPromptTemplate.from_messages([ 
    ('system', """You are an expert research planner. 
You receive a research question and break it into focused sub-questions. 
Rules: - Generate exactly {num_questions} sub-questions - Each sub-question must be specific and searchable - Together they must fully cover the original question - Return ONLY the questions, one per line, numbered 1. 2. 3. - No preamble, no explanation"""), 
    ('human', 'Research question: {question}'), 
]) 


def planner_node(state: ResearchState) -> dict: 
    """ 
    LangGraph node — Planner Agent. 
    Decomposes research question into sub-questions. 
    """ 
    settings = get_settings() 
    logger.info('[Planner] Decomposing question...') 

    llm = get_llm() 
    chain = PLANNER_PROMPT | llm 

    response = chain.invoke({ 
        'question': state['question'], 
        'num_questions': settings.num_sub_questions, 
    }) 

    # Parse numbered list from response 
    lines = [l.strip() for l in response.content.strip().split('\n') if l.strip()] 
    sub_questions = [] 
    for line in lines[:settings.num_sub_questions]: 
        if line and line[0].isdigit() and '.' in line: 
            sub_questions.append(line.split('.', 1)[1].strip()) 
        elif line: 
            sub_questions.append(line) 

    logger.info(f'[Planner] Generated {len(sub_questions)} sub-questions') 
    for i, q in enumerate(sub_questions, 1): 
        logger.info(f'  {i}. {q}') 

    return {'sub_questions': sub_questions, 'retry_count': 0} 