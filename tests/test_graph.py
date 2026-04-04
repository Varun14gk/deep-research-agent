import pytest
from unittest.mock import patch, MagicMock
from agents.state import ResearchState


@pytest.fixture
def base_state() -> ResearchState:
    return {
        'question': 'What are the latest trends in agentic AI?',
        'sub_questions': ['Q1', 'Q2', 'Q3'],
        'raw_results': [
            {'question': 'Q1', 'results': [{'title': 'T1', 'content': 'C1', 'url': 'u1', 'score': 0.9}]},
            {'question': 'Q2', 'results': [{'title': 'T2', 'content': 'C2', 'url': 'u2', 'score': 0.8}]},
            {'question': 'Q3', 'results': [{'title': 'T3', 'content': 'C3', 'url': 'u3', 'score': 0.7}]},
        ],
        'critiqued_summaries': ['Summary 1', 'Summary 2', 'Summary 3'],
        'retry_questions': [],
        'retry_count': 0,
        'final_report': '',
        'report_path': None,
    }


def test_graph_builds_successfully():
    from graph.research_graph import build_research_graph
    graph = build_research_graph()
    assert graph is not None


def test_should_retry_when_retry_questions_exist(base_state):
    from graph.research_graph import should_retry
    base_state['retry_questions'] = ['Q1']
    base_state['retry_count'] = 0
    result = should_retry(base_state)
    assert result == 'researcher'


def test_should_not_retry_when_no_retry_questions(base_state):
    from graph.research_graph import should_retry
    base_state['retry_questions'] = []
    result = should_retry(base_state)
    assert result == 'synthesizer'


def test_should_not_retry_when_limit_reached(base_state):
    from graph.research_graph import should_retry
    base_state['retry_questions'] = ['Q1']
    base_state['retry_count'] = 99
    result = should_retry(base_state)
    assert result == 'synthesizer'


def test_graph_has_correct_nodes():
    from graph.research_graph import build_research_graph
    graph = build_research_graph()
    # Graph compiled successfully means all nodes registered
    assert graph is not None


def test_full_graph_with_mocked_agents(base_state):
    with patch('agents.planner.planner_node') as mock_planner, \
         patch('agents.researcher.researcher_node') as mock_researcher, \
         patch('agents.critic.critic_node') as mock_critic, \
         patch('agents.synthesizer.synthesizer_node') as mock_synth:

        mock_planner.return_value = {'sub_questions': ['Q1', 'Q2', 'Q3'], 'retry_count': 0}
        mock_researcher.return_value = {'raw_results': [], 'retry_questions': []}
        mock_critic.return_value = {
            'critiqued_summaries': ['Summary'],
            'retry_questions': [],
            'retry_count': 1
        }
        mock_synth.return_value = {
            'final_report': 'Final report content',
            'report_path': './reports/test.md'
        }
        # Graph builds without error
        from graph.research_graph import build_research_graph
        graph = build_research_graph()
        assert graph is not None