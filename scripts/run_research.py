# CLI runner — use without starting the server 
""" 
Run research directly from command line. 
Usage: python scripts/run_research.py 
""" 
from graph.research_graph import build_research_graph 
from config.settings import get_settings 

settings = get_settings() 

print(f'Deep Research AI Agent') 
print(f'Provider: {settings.llm_provider} / {settings.llm_model}') 
print('-' * 60) 

question = input('Enter your research question: ').strip() 
if not question: 
    print('No question provided.') 
    exit(1) 

print(f'\nStarting research pipeline...') 
graph = build_research_graph() 
result = graph.invoke({'question': question}) 

print('\n' + '='*60) 
print(result['final_report']) 
print('='*60) 
print(f"\nReport saved to: {result.get('report_path', 'Not saved')}") 