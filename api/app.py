# FastAPI application 
from fastapi import FastAPI 
from fastapi.middleware.cors import CORSMiddleware 
from api.routes import router 
from config.settings import get_settings 
import logging 

logging.basicConfig(level=logging.INFO, 
    format='%(asctime)s — %(name)s — %(levelname)s — %(message)s') 

settings = get_settings() 
app = FastAPI(title='Deep Research AI Agent', version='1.0.0') 
app.add_middleware(CORSMiddleware, allow_origins=['*'], 
    allow_methods=['*'], allow_headers=['*']) 
app.include_router(router) 

if __name__ == '__main__': 
    import uvicorn 
    uvicorn.run('api.app:app', host=settings.api_host, 
        port=settings.api_port, reload=True) 