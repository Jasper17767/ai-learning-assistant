from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app import graph_pipeline as pipeline, online_learning as online, project_path
from app.code_research import CodeWorkflow
from test_project_path import sample, INTAKE

BUILD_CORE = pipeline.build_core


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


def test_review_transport_failure_retries_same_candidate_without_editing(monkeypatch):
    calls = []
    material = {'knowledge': {'nodes': ['kept']}}
    def evaluate(goal, plan, candidate, bank, did):
        calls.append(deepcopy(candidate))
        candidate['changed_by_reviewer'] = True
        if len(calls) == 1:
            raise OSError('temporary transport failure')
        return evaluation(98)
    monkeypatch.setattr(online, 'evaluate_graph', evaluate)
    history, artifacts = [{}], {}
    result = pipeline.score_candidate('目标', None, material, [], 1, lambda *a: None, artifacts.__setitem__, history)
    assert result['passed'] and result['review_count'] == 5 and len(calls) == 6
    assert all(candidate == material for candidate in calls)
    assert history[0]['evaluation_errors'][0]['review_number'] == 1


def test_review_outage_preserves_original_and_reports_evaluation_failure(monkeypatch, configured_pipeline):
    search, supplement, propose, *_ = configured_pipeline
    judge = Mock(side_effect=OSError('provider unavailable'))
    monkeypatch.setattr(online, 'evaluate_graph', judge)
    artifacts = {}
    with pytest.raises(online.GraphEvaluationError):
        pipeline.build_code_material('目标', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert judge.call_count == 2 and propose.call_count == 1 and search.call_count == 1
    assert len(artifacts['attempts']) == 1
    assert artifacts['failure']['code'] == 'evaluation_failed'
    assert artifacts['attempts'][0]['candidate']


def test_empty_patch_stops_without_consuming_remaining_rounds(monkeypatch, configured_pipeline):
    propose = configured_pipeline[2]
    graph = configured_pipeline[3]
    propose.side_effect = [graph, project_path.GraphRepairError('修复未产生有效修改')]
    monkeypatch.setattr(online, 'evaluate_graph', lambda *a: evaluation(94))
    artifacts = {}
    with pytest.raises(project_path.GraphRepairError):
        pipeline.build_code_material('目标', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert propose.call_count == 2 and len(artifacts['attempts']) == 2
    assert artifacts['failure']['code'] == 'repair_stalled'
    assert artifacts['attempts'][0]['candidate']


@pytest.mark.parametrize('stage', ['supplement', 'evaluation'])
def test_account_failure_stops_once_and_preserves_artifacts(monkeypatch, configured_pipeline, stage):
    from app.model import ModelServiceError
    search, supplement, propose, *_ = configured_pipeline
    failed = Mock(side_effect=ModelServiceError(402, 'deepseek'))
    monkeypatch.setattr(pipeline if stage == 'supplement' else online,
                        'supplement' if stage == 'supplement' else 'evaluate_graph', failed)
    artifacts = {}
    with pytest.raises(ModelServiceError):
        pipeline.build_code_material('整理文本并核对结果', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert failed.call_count == search.call_count == 1
    assert len(artifacts['attempts']) == 1
    assert artifacts['failure']['stage'] == stage
    assert artifacts['failure']['retryable'] is False
    assert artifacts['failure']['http_status'] == 402
    assert artifacts['evidence_chunks'] and artifacts['plan']
    if stage == 'evaluation':
        assert artifacts['attempts'][0]['candidate']


def test_quote_failures_save_all_issues_and_reuse_completed_research(monkeypatch, configured_pipeline):
    search, supplement, propose, graph, *_ = configured_pipeline
    broken = graph.model_copy(deep=True)
    for i in [0, 2]:
        broken.concepts[i].quote = 'An invented quote that has no source.'
    propose.side_effect = [broken, graph.model_copy(deep=True)]
    monkeypatch.setattr(online, 'evaluate_graph', lambda *a: evaluation(98))
    artifacts = {}
    result = pipeline.build_code_material('整理文本并核对结果', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert result['evaluation']['passed']
    assert search.call_count == supplement.call_count == 1
    assert {issue['id'] for issue in artifacts['attempts'][0]['validation_issues']} == {'0', '2'}
    assert artifacts['attempts'][0]['candidate'] == broken.model_dump()
    assert 'id=0' in propose.call_args_list[1].args[3][0]
    assert 'id=2' in propose.call_args_list[1].args[3][0]


@pytest.fixture
def configured_pipeline(monkeypatch):
    graph, plan, sources = sample(False)
    workflow = CodeWorkflow(synthesis='两个案例都先读取输入再生成预测并检验结果', blocks=[dict(
        id=f'b{i}', title=stage.title, inputs='上一步输出', outputs='本步骤结果', purpose='为本阶段提供必要输入和产出',
        depends_on=[f'b{i-1}'] if i else [], concepts=plan.essential_concepts[i*2:i*2+2],
        search_queries=['query one', 'query two'], code_evidence=[dict(example=j, path='main.py',
            start_line=1, end_line=1, quote='print(input_data)') for j in (1, 2)]) for i, stage in enumerate(plan.stages)])
    core = pipeline.CoreGraph(concepts=[pipeline.CoreConcept(**node.model_dump(exclude={'stage', 'quote', 'need'}),
        block_id=f'b{i//2}') for i, node in enumerate(graph.concepts)], relations=[r.model_dump() for r in graph.relations])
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


def test_already_read_excerpt_can_be_readmitted_without_duplicate_text():
    chunk = dict(url='https://docs.python.org/a', section='定义', snippet='原文定义', source_sha256='a')
    record = dict(url=chunk['url'], sha256='a', score=90, exact_quotes=True, authority='recognized_primary')
    bank, accepted = [chunk.copy()], {}
    online.extend_bank(bank, accepted, [chunk], {'accepted': [record]})
    assert bank == [chunk] and accepted[chunk['url']] == record


def test_external_access_failure_stops_without_six_repeated_calls(monkeypatch, configured_pipeline):
    search = configured_pipeline[0]
    search.side_effect = pipeline.GitHubAccessError('GitHub访问受限')
    artifacts = {}
    with pytest.raises(pipeline.GitHubAccessError):
        pipeline.build_code_material('图像分类', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert search.call_count == 1
    assert artifacts['attempts'][0]['decision'] == 'blocked_external_access'
    assert 'evaluation' not in artifacts


def test_exhausted_example_search_stops_without_six_new_searches(monkeypatch, configured_pipeline):
    search = configured_pipeline[0]
    search.side_effect = pipeline.ExampleSearchExhausted('没有合格案例，已保留拒绝记录')
    artifacts = {}
    with pytest.raises(pipeline.ExampleSearchExhausted, match='没有合格案例'):
        pipeline.build_code_material('图像分类', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert search.call_count == 1
    assert len(artifacts['attempts']) == 1
    assert artifacts['attempts'][0]['decision'] == 'search_exhausted'
    assert artifacts['repair_status']['decision'] == 'search_exhausted'


def test_retrieval_budget_failure_stops_without_restarting(monkeypatch, configured_pipeline):
    search = configured_pipeline[0]
    search.side_effect = pipeline.ResearchBudgetExceeded('time_budget_exceeded')
    artifacts = {}
    with pytest.raises(pipeline.ResearchBudgetExceeded):
        pipeline.build_code_material('目标', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert search.call_count == 1
    assert artifacts['attempts'][0]['decision'] == 'time_budget_exceeded'


def test_workflow_failure_reports_actual_stage_without_graph_rounds(monkeypatch, configured_pipeline):
    operation = Mock(side_effect=pipeline.WorkflowSynthesisError('综合代码流程失败：证据编号越界'))
    monkeypatch.setattr(pipeline, 'synthesize', operation)
    artifacts = {}
    with pytest.raises(pipeline.WorkflowSynthesisError, match='证据编号越界'):
        pipeline.build_code_material('目标', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert operation.call_count == 1 and len(artifacts['attempts']) == 1
    assert artifacts['failure']['stage'] == 'workflow'
    assert artifacts['attempts'][0]['decision'] == 'workflow_failed'
    assert 'evaluation' not in artifacts


def test_incomplete_stage_does_not_claim_failed_scores(monkeypatch, configured_pipeline):
    monkeypatch.setattr(pipeline, 'build_core', Mock(side_effect=ValueError('测试核心图谱证据缺失')))
    artifacts = {}
    with pytest.raises(ValueError, match='核心图谱连续重试后仍失败：测试核心图谱证据缺失'):
        pipeline.build_code_material('目标', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert artifacts['failure']['stage'] == 'core_graph'
    assert 'evaluation' not in artifacts


def test_exhausted_plan_does_not_repeat_candidate_rounds(monkeypatch, configured_pipeline):
    operation = Mock(side_effect=project_path.PlanGenerationError('计划格式重试已用尽'))
    monkeypatch.setattr(project_path, 'design', operation)
    artifacts, events = {}, []
    with pytest.raises(project_path.PlanGenerationError):
        pipeline.build_code_material('整理文本并检验结果', 1, lambda *a: events.append(a), artifacts.__setitem__, INTAKE)
    assert operation.call_count == 1 and len(artifacts['attempts']) == 1
    assert configured_pipeline[0].call_count == 1
    assert configured_pipeline[1].call_count == 0
    assert artifacts['core_graph'] and artifacts['code_workflow']
    assert artifacts['failure']['stage'] == 'plan'
    assert artifacts['attempts'][0]['decision'] == 'plan_failed'
    assert any(event[0] == 'planning' for event in events)
    assert 'evaluation' not in artifacts


def test_core_relation_types_are_constrained_in_model_schema():
    schema = pipeline.CoreGraph.model_json_schema()
    assert set(schema['$defs']['CoreRelation']['properties']['type']['enum']) == {'prerequisite', 'contains', 'is_a', 'related'}


def test_core_validation_feedback_is_sent_to_generator(monkeypatch, configured_pipeline):
    core, workflow = configured_pipeline[5], configured_pipeline[4]
    examples = [{'repository': 'owner/repo', 'commit': 'abc', 'files': [
        {'path': 'main.py', 'content': 'print(input_data)', 'url': 'https://example.com/code', 'sha256': 'x'}]}]
    observed = []
    def generate(prompt, context, *args, **kwargs):
        observed.append(context)
        result = core.model_copy(deep=True)
        result.relations[0].target = result.relations[0].source
        return result
    monkeypatch.setattr(online, 'structured', generate)
    with pytest.raises(ValueError, match='自环'):
        BUILD_CORE('目标', workflow, examples, 1, ['前一轮错误'])
    assert observed[0]['validation_errors'] == ['前一轮错误']


@pytest.mark.parametrize('stage', ['synthesize', 'build_core', 'design', 'supplement'])
def test_setup_failure_reuses_completed_stages_instead_of_searching_again(monkeypatch, configured_pipeline, stage):
    search, supplement, propose, graph, workflow, core, bank = configured_pipeline
    _, plan, _ = sample(False)
    outputs = {'synthesize': workflow, 'build_core': (core, deepcopy(bank)),
               'design': plan, 'supplement': [{'block_id': 'b0'}]}
    operation = Mock(side_effect=[ValueError('temporary stage failure'), outputs[stage]])
    monkeypatch.setattr(project_path if stage == 'design' else pipeline, stage, operation)
    monkeypatch.setattr(online, 'evaluate_graph', lambda *args: evaluation(98))
    artifacts = {}
    result = pipeline.build_code_material('图像分类', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert result['material']['status'] == 'ready'
    assert operation.call_count == 2 and search.call_count == 1
    assert len(artifacts['generation_sources']) == 1
    assert artifacts['attempts'][0]['decision'] == 'retry_incomplete'


def test_single_example_can_continue_through_five_reviews(monkeypatch, configured_pipeline):
    search = configured_pipeline[0]
    search.return_value = search.return_value[:1]
    monkeypatch.setattr(online, 'evaluate_graph', lambda *args: evaluation(98))
    artifacts = {}
    result = pipeline.build_code_material('图像分类', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert result['material']['status'] == 'ready' and result['evaluation']['review_count'] == 5
    assert result['example_policy'] == {'count': 1, 'mode': 'single'}
    assert artifacts['generation_sources']['1']['example_policy']['count'] == 1


def test_single_exhausted_example_preserves_reason_and_all_five_reviews(monkeypatch, configured_pipeline):
    from app.code_research import ExampleSelection
    search = configured_pipeline[0]
    search.return_value = ExampleSelection(search.return_value[:1], 'single_candidate_exhausted')
    monkeypatch.setattr(online, 'evaluate_graph', lambda *args: evaluation(98))
    artifacts = {}
    result = pipeline.build_code_material('整理文本并检查结果', 1, lambda *a: None, artifacts.__setitem__, INTAKE)
    assert result['evaluation']['review_count'] == 5
    assert result['example_policy'] == dict(count=1, mode='single_candidate_exhausted')
    assert artifacts['generation_sources']['1']['example_policy'] == result['example_policy']
