# scores results, triggers re-search if needed 
from langchain_core.prompts import ChatPromptTemplate
from core.llm_factory import get_llm 
from agents.state import ResearchState 
from config.settings import get_settings 
import logging, json, re 

logger = logging.getLogger(__name__) 

CRITIC_PROMPT = ChatPromptTemplate.from_messages([ 
    ('system', """You are a research quality critic. 
Evaluate search results for relevance and quality. 
Return a JSON object with: - score: integer 1-5 (5 = highly relevant, 1 = irrelevant) - summary: 2-3 sentence summary of the best results - needs_retry: boolean (true if score < {min_score}) 
Return ONLY valid JSON. No markdown, no explanation."""), 
    ('human', 'Question: {question}\n\nResults: {results}'), 
]) 


def _evaluate_single(question: str, results: list, settings) -> dict: 
    """Evaluate a single sub-question's results.""" 
    if not results: 
        return {'score': 0, 'summary': 'No results found.', 'needs_retry': True} 

    llm = get_llm() 
    chain = CRITIC_PROMPT | llm 

    results_text = '\n'.join([ 
        f"Title: {r['title']}\nContent: {r['content']}" 
        for r in results[:3] 
    ]) 

    try: 
        response = chain.invoke({ 
            'question': question, 
            'results': results_text, 
            'min_score': settings.critic_min_score, 
        }) 
        # Extract JSON from response 
        content = response.content.strip() 
        json_match = re.search(r'\{.*\}', content, re.DOTALL) 
        if json_match: 
            return json.loads(json_match.group()) 
        return {'score': 3, 'summary': content[:500], 'needs_retry': False} 
    except Exception as e: 
        logger.error(f'[Critic] Evaluation error: {e}') 
        return {'score': 3, 'summary': results[0]['content'][:300], 'needs_retry': False} 


def critic_node(state: ResearchState) -> dict: 
    """ 
    LangGraph node — Critic Agent. 
    Scores each result set. Flags low-quality ones for retry. 
    """ 
    settings = get_settings() 
    logger.info('[Critic] Evaluating results...') 

    summaries = [] 
    retry_questions = [] 
    retry_count = state.get('retry_count', 0) 

    for item in state['raw_results']: 
        evaluation = _evaluate_single( 
            item['question'], item['results'], settings 
        ) 
        logger.info(f"[Critic] Score {evaluation['score']}/5 for: {item['question'][:50]}") 

        if evaluation['needs_retry'] and retry_count < settings.max_research_retries: 
            retry_questions.append(item['question']) 
            logger.info(f"[Critic] Flagged for retry: {item['question'][:50]}") 
        else: 
            summaries.append(evaluation['summary']) 

    return { 
        'critiqued_summaries': summaries, 
        'retry_questions': retry_questions, 
        'retry_count': retry_count + 1, 
    }