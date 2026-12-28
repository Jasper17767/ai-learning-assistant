from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app import graph_pipeline as pipeline, online_learning as online, project_path
from app.code_research import CodeWorkflow
from test_project_path import sample, INTAKE


def evaluation(score, passed=None):
    return dict(score=score, passed=score >= 95 if passed is None else passed, shortfalls=[],
                structural=dict(passed=True, checks={'citations': True}),
                semantic=dict(incorrect_relations=[], critical_issues=[], missing_concepts=[],
                              repair_instructions=['修正已有节点定义'] if score < 95 else [], dimensions=[]))


@pytest.mark.parametrize('project', [True, False])
def test_unified_threshold(project):
    review = SimpleNamespace(critical_issues=[], missing_concepts=[], incorrect_relations=[])
    assert online.meets_standard(project, True, 95, [], review)
    assert not online.meets_standard(project, True, 94.99, [], review)
    assert not online.meets_standard(project, False, 100, [], review)
    review.incorrect_relations = ['错边']
    assert not online.meets_standard(project, True, 100, [], review)


@pytest.mark.parametrize('scores,decision', [([100, 98, 97, 96, 95], 'accept'),
    ([100, 100, 94, 100, 100], 'patch'), ([100, 100, 85, 100, 100], 'patch'),
    ([100, 100, 84.9, 100, 100], 'restart')])
def test_five_frozen_reviews_use_minimum(monkeypatch, scores, decision):
    inputs = []
    def evaluate(goal, plan, material, bank, did):
        inputs.append(deepcopy(material))
        material['mutated'] = True
        return evaluation(scores[len(inputs)-1])
    monkeypatch.setattr(online, 'evaluate_graph', evaluate)
    artifacts, history = {}, [{}]
    material = {'knowledge': {'nodes': []}}
    out = pipeline.score_candidate('目标', None, material, [], 1, lambda *a: None, artifacts.__setitem__, history)
    assert len(inputs) == 5 and all(item == material for item in inputs)
    assert out['score'] == min(scores) and out['decision'] == decision
    assert len({review['candidate_sha256'] for review in out['reviews']}) == 1
    assert history[0]['reviews'] == out['reviews']


def test_high_score_cannot_override_a_critical_defect(monkeypatch):
    monkeypatch.setattr(online, 'evaluate_graph', lambda *args: evaluation(100, False))
    result = pipeline.score_candidate('goal', None, {}, [], 1, lambda *a: None, lambda *a: None, [{}])
    assert not result['passed'] and result['decision'] == 'patch'


@pytest.fixture
def configured_pipeline(monkeypatch):
    graph, plan, sources = sample(False)
    workflow = CodeWorkflow(synthesis='两个案例都先读取输入再生成预测并检验结果', blocks=[dict(
        id=f'b{i}', title=stage.title, inputs='上一步输出', outputs='本步骤结果', purpose='为本阶段提供必要输入和产出',
        depends_on=[f'b{i-1}'] if i else [], concepts=plan.essential_concepts[i*2:i*2+2],
        search_queries=['query one', 'query two'], code_evidence=[dict(example=j, path='main.py',
            start_line=1, end_line=1, quote='print(input_data)') for j in (1, 2)]) for i, stage in enumerate(plan.stages)])
    core = pipeline.CoreGraph(concepts=[pipeline.CoreConcept(**node.model_dump(exclude={'stage', 'quote', 'need'}),
        block_id=f'b{i//2}') for i, node in enumerate(graph.concepts)], relations=graph.relations)
    bank = [dict(snippet=row['text'], section='原理', url='https://docs.python.org/' + str(i),
                 source_sha256=str(i)) for i, row in enumerate(sources)]
    search = Mock(return_value=[{'repository': 'owner/one'}, {'repository': 'other/two'}])
    monkeypatch.setattr(pipeline, 'find_examples', search)
    monkeypatch.setattr(pipeline, 'synthesize', lambda *args: workflow)
    monkeypatch.setattr(pipeline, 'build_core', lambda *args: (core, deepcopy(bank)))
    monkeypatch.setattr(project_path, 'design', lambda *args: plan.model_copy(deep=True))
    supplement = Mock(return_value=[{'block_id': 'b0'}])
    monkeypatch.setattr(pipeline, 'supplement', supplement)
    propose = Mock(side_effect=lambda *args: graph.model_copy(deep=True))
    monkeypatch.setattr(project_path, 'propose', propose)
    monkeypatch.setattr(project_path, 'audit_graph', lambda g, p, d, s, i, candidate: project_path.assemble(candidate, p, s, d))
    return search, supplement, propose, graph, workflow, core, bank


@pytest.mark.parametrize('minimum,searches', [(94, 1), (85, 1), (84, 2)])
def test_patch_or_restart_after_exactly_five_reviews(monkeypatch, configured_pipeline, minimum, searches):
    search, supplement, propose, *_ = configured_pipeline
    judge = Mock(side_effect=[evaluation(score) for score in [100, 100, minimum, 100, 100] + [98] * 5])
    monkeypatch.setattr(online, 'evaluate_graph', judge)
    artifacts = {}
    result = online.build_online_material('图像分类', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert result['material']['status'] == 'ready' and result['evaluation']['score'] == 98
    assert judge.call_count == 10 and search.call_count == searches and supplement.call_count == searches
    first, second = artifacts['attempts']
    assert first['evaluation']['score'] == minimum
    assert first['decision'] == ('patch' if searches == 1 else 'restart')
    assert second['mode'] == ('patch' if searches == 1 else 'restart')
    if searches == 1:
        assert propose.call_args_list[1].args[-1] is not None
        assert '评分原文证据' in propose.call_args_list[1].args[3][-1]
    else:
        assert propose.call_args_list[1].args[-1] is None


def test_round_limit_never_publishes_unqualified_draft(monkeypatch, configured_pipeline):
    monkeypatch.setattr(online, 'evaluate_graph', lambda *args: evaluation(88))
    monkeypatch.setattr(pipeline, 'MAX_CANDIDATES', 2)
    artifacts = {}
    with pytest.raises(ValueError, match='未发布图谱'):
        pipeline.build_code_material('图像分类', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert len(artifacts['attempts']) == 2
    assert all(len(row['reviews']) == 5 for row in artifacts['attempts'])
    assert 'publication' not in artifacts


def test_missing_core_concept_cannot_be_published(configured_pipeline):
    _, _, _, graph, workflow, core, bank = configured_pipeline
    refs = [{'id': i, 'text': chunk['snippet']} for i, chunk in enumerate(bank, 1)]
    _, plan, _ = sample(False)
    material = project_path.assemble(graph, plan, refs, 1)
    material['knowledge']['nodes'].pop()
    with pytest.raises(ValueError, match='遗漏核心知识'):
        pipeline.validate_enrichment(core, workflow, material, bank)


def test_evidence_bank_is_append_only_and_deduplicated():
    chunks = [dict(url='https://docs.python.org/a', section='定义', snippet='原文定义' * 20, source_sha256='a')]
    report = dict(accepted=[dict(url=chunks[0]['url'], sha256='a', score=90, exact_quotes=True, authority='recognized_primary')])
    bank, accepted = [], {}
    online.extend_bank(bank, accepted, chunks * 2, report)
    assert bank == chunks and len(accepted) == 1


def test_external_access_failure_stops_without_six_repeated_calls(monkeypatch, configured_pipeline):
    search = configured_pipeline[0]
    search.side_effect = pipeline.GitHubAccessError('GitHub访问受限')
    artifacts = {}
    with pytest.raises(pipeline.GitHubAccessError):
        pipeline.build_code_material('图像分类', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert search.call_count == 1
    assert artifacts['attempts'][0]['decision'] == 'blocked_external_access'
    assert 'evaluation' not in artifacts


def test_single_example_can_continue_through_five_reviews(monkeypatch, configured_pipeline):
    search = configured_pipeline[0]
    search.return_value = search.return_value[:1]
    monkeypatch.setattr(online, 'evaluate_graph', lambda *args: evaluation(98))
    artifacts = {}
    result = pipeline.build_code_material('图像分类', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert result['material']['status'] == 'ready' and result['evaluation']['review_count'] == 5
    assert result['example_policy'] == {'count': 1, 'mode': 'single_rate_limited'}
    assert artifacts['generation_sources']['1']['example_policy']['count'] == 1
