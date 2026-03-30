# centralized configuration 
from pydantic_settings import BaseSettings 
from functools import lru_cache 
from typing import Literal 


class Settings(BaseSettings): 
    # LLM 
    llm_provider: Literal['groq','openai','anthropic','gemini','ollama'] = 'groq' 
    llm_model: str = 'llama-3.1-70b-versatile' 

    # API Keys 
    groq_api_key: str = '' 
    openai_api_key: str = '' 
    anthropic_api_key: str = '' 
    gemini_api_key: str = '' 

    # Ollama 
    ollama_base_url: str = 'http://localhost:11434' 

    # Tavily 
    tavily_api_key: str = '' 
    tavily_max_results: int = 3 
    tavily_search_depth: str = 'basic' 

    # Agent settings 
    num_sub_questions: int = 3 
    critic_min_score: int = 3 
    max_research_retries: int = 2 

    # API 
    api_port: int = 8001 
    api_host: str = '0.0.0.0' 
    reports_path: str = './reports' 

    class Config: 
        env_file = '.env' 
        case_sensitive = False 


@lru_cache() 
def get_settings() -> Settings: 
    return Settings()