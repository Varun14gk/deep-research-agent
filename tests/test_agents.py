# unit tests for individual agents 
import pytest 
from unittest.mock import patch, MagicMock 
from agents.planner import planner_node 
from agents.state import ResearchState 


@pytest.fixture 
def base_state() -> ResearchState: 
    return { 
        'question': 'What are the latest trends in agentic AI?', 
        'sub_questions': [], 
        'raw_results': [], 
        'critiqued_summaries': [], 
        'retry_questions': [], 
        'retry_count': 0, 
        'final_report': '', 
        'report_path': None, 
    } 


def test_planner_generates_sub_questions(base_state): 
    mock_llm = MagicMock() 
    mock_response = MagicMock() 
    mock_response.content = '1. What is an AI agent?\n2. What are agent frameworks?\n3. What are use cases?' 
    mock_llm.invoke.return_value = mock_response 
    with patch('agents.planner.get_llm', return_value=mock_llm): 
        result = planner_node(base_state) 
        assert 'sub_questions' in result 
        assert len(result['sub_questions']) == 3 


def test_planner_parses_numbered_list(base_state): 
    mock_llm = MagicMock() 
    mock_response = MagicMock() 
    mock_response.content = '1. First question\n2. Second question\n3. Third question' 
    mock_llm.invoke.return_value = mock_response 
    with patch('agents.planner.get_llm', return_value=mock_llm): 
        result = planner_node(base_state) 
        assert result['sub_questions'][0] == 'First question' 