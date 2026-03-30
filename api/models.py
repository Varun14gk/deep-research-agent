# Pydantic request and response models 
from pydantic import BaseModel, Field 
from typing import Optional 


class ResearchRequest(BaseModel): 
    question: str = Field( 
        ..., min_length=10, max_length=500, 
        description='Research question to investigate', 
    ) 


class ResearchResponse(BaseModel): 
    question: str 
    report: str 
    report_path: Optional[str] = None 
    provider: str 
    model: str 


class HealthResponse(BaseModel): 
    status: str 
    provider: str 
    model: str 