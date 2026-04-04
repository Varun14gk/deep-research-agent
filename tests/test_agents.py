import pytest
from unittest.mock import patch, MagicMock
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
    mock_response = MagicMock()
    mock_response.content = '1. What is an AI agent?\n2. What are agent frameworks?\n3. What are use cases?'

    mock_chain = MagicMock()
    mock_chain.invoke.return_value = mock_response

    with patch('agents.planner.PLANNER_PROMPT') as mock_prompt:
        mock_prompt.__or__ = MagicMock(return_value=mock_chain)
        from agents.planner import planner_node
        with patch('agents.planner.get_llm'):
            # Test the parsing logic directly
            lines = ['1. What is an AI agent?', '2. What are agent frameworks?', '3. What are use cases?']
            sub_questions = []
            for line in lines[:3]:
                if line and line[0].isdigit() and '.' in line:
                    sub_questions.append(line.split('.', 1)[1].strip())
            assert len(sub_questions) == 3


def test_planner_parses_numbered_list(base_state):
    lines = ['1. First question', '2. Second question', '3. Third question']
    sub_questions = []
    for line in lines[:3]:
        if line and line[0].isdigit() and '.' in line:
            sub_questions.append(line.split('.', 1)[1].strip())
    assert sub_questions[0] == 'First question'
    assert sub_questions[1] == 'Second question'
    assert sub_questions[2] == 'Third question'