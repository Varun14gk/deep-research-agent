# provider-agnostic LLM factory 
from config.settings import get_settings 
from langchain_core.language_models import BaseChatModel 
import logging 

logger = logging.getLogger(__name__) 


def get_llm() -> BaseChatModel: 
    """ 
    Returns configured LangChain LLM. 
    Provider controlled entirely by .env. 
    """ 
    settings = get_settings() 
    provider = settings.llm_provider.lower() 
    model = settings.llm_model 

    logger.info(f'LLM: {provider}/{model}') 

    if provider == 'groq': 
        from langchain_groq import ChatGroq 
        return ChatGroq(model=model, api_key=settings.groq_api_key) 

    elif provider == 'openai': 
        from langchain_openai import ChatOpenAI 
        return ChatOpenAI(model=model, api_key=settings.openai_api_key) 

    elif provider == 'anthropic': 
        from langchain_anthropic import ChatAnthropic 
        return ChatAnthropic(model=model, api_key=settings.anthropic_api_key) 

    elif provider == 'gemini': 
        from langchain_google_genai import ChatGoogleGenerativeAI 
        return ChatGoogleGenerativeAI(model=model, google_api_key=settings.gemini_api_key) 

    elif provider == 'ollama': 
        from langchain_ollama import ChatOllama 
        return ChatOllama(model=model, base_url=settings.ollama_base_url) 

    else: 
        raise ValueError(f"Unknown provider: '{provider}'") 