from types import SimpleNamespace

import pytest

from app import code_research as code, graph_pipeline as pipeline, online_learning as online
from test_graph_repair import configured_pipeline
from test_online_learning import lesson_material

SUPPLEMENT = pipeline.supplement


def test_github_example_uses_commit_and_verified_code_quote(monkeypatch):
    calls = []
    def api(path, params=None):
        calls.append(path)
        if '/commits/' in path:
            return {'sha': 'abc123'}
        if '/git/trees/' in path:
            return {'tree': [dict(type='blob', path='example.py', size=200)]}
        return dict(default_branch='main', license={'spdx_id': 'MIT'}, stargazers_count=10)
    monkeypatch.setattr(code, 'github_json', api)
    text = 'def classify(data):\n    return [int(value > 0) for value in data]\n' * 3
    downloads = []
    def download(url, **kwargs):
        downloads.append(url)
        return url, text.encode(), 'text/plain'
    monkeypatch.setattr(code, 'download', download)
    def model(prompt, context, schema, **kwargs):
        if schema is code.FileSelection:
            return schema(paths=['example.py'])
        return schema(relevance=40, clarity=25, completeness=25, reproducibility=8,
                      reason='代码提供完整的输入转换和输出逻辑，适合阅读和验证', path='example.py', quote='return [int(value > 0) for value in data]')
    monkeypatch.setattr(code, 'structured', model)
    result = code.read_example({'full_name': 'example/learning'}, '分类')
    assert result['commit'] == 'abc123' and result['review']['score'] == 98
    assert downloads == ['https://raw.githubusercontent.com/example/learning/abc123/example.py']
    assert 'repos/example/learning/git/trees/abc123' in calls
    assert result['files'][0]['content'] == text and result['files'][0]['sha256']


def test_two_examples_must_not_reuse_identical_code(monkeypatch):
    monkeypatch.setattr(code, 'structured', lambda *args, **kwargs: code.RepositoryQueries(queries=['one', 'two']))
    monkeypatch.setattr(code, 'github_json', lambda *args, **kwargs: {'items': [
        {'full_name': name} for name in ['a/one', 'b/copy', 'c/two']]})
    def example(repository, goal):
        name = repository['full_name']
        return dict(repository=name, commit='sha', review={'score': 95},
                    files=[{'text_sha256': 'different' if name == 'c/two' else 'same'}])
    monkeypatch.setattr(code, 'read_example', example)
    artifacts = {}
    result = code.find_examples('goal', lambda *a: None, artifacts.__setitem__)
    assert [row['repository'] for row in result] == ['a/one', 'c/two']
    assert artifacts['code_examples']['rejected'][0]['repository'] == 'b/copy'


def test_workflow_requires_two_real_line_references(monkeypatch, configured_pipeline):
    workflow = configured_pipeline[4].model_copy(deep=True)
    examples = [{'files': [{'path': 'main.py', 'content': 'print(input_data)'}]} for _ in range(2)]
    monkeypatch.setattr(code, 'structured', lambda *args, **kwargs: workflow)
    assert code.synthesize('goal', examples) == workflow
    workflow.blocks[0].code_evidence[1].quote = 'fabricated source'
    with pytest.raises(ValueError, match='行号或逐字引文'):
        code.synthesize('goal', examples)
    workflow.blocks[0].code_evidence[1].quote = 'print(input_data)'
    workflow.blocks[1].depends_on = ['absent-block']
    with pytest.raises(ValueError, match='依赖不存在'):
        code.synthesize('goal', examples)


def test_supplement_searches_every_workflow_block(monkeypatch, configured_pipeline):
    workflow = configured_pipeline[4]
    searches = []
    def search(query):
        searches.append(query)
        return [dict(url='https://docs.python.org/' + str(len(searches)), title='教学资料')]
    monkeypatch.setattr(pipeline, 'search_web', search)
    monkeypatch.setattr(pipeline, 'read_page', lambda url: dict(url=url, text='真实原文', authority='recognized_primary'))
    def review(goal, plan, pages):
        url = next(iter(pages))
        return [dict(url=url, section='定义', snippet='原文原理定义' + url, source_sha256=url)], dict(
            accepted=[dict(url=url, sha256=url, score=90, exact_quotes=True, authority='recognized_primary')])
    monkeypatch.setattr(online, 'review_sources', review)
    _, plan, _ = __import__('test_project_path').sample(False)
    artifacts, bank = {}, []
    result = SUPPLEMENT('goal', plan, workflow, lambda *a: None, artifacts.__setitem__, bank, {}, {}, [])
    assert len(searches) == 6 and len(result) == len(workflow.blocks)
    assert all(row['urls'] for row in result) and len(bank) == 3
    assert {row['block_id'] for row in artifacts['block_research']} == {block.id for block in workflow.blocks}


@pytest.mark.parametrize('bad', ['missing', 'quote', 'target', 'chunk'])
def test_semantic_score_requires_resolving_evidence(monkeypatch, bad):
    material, chunks = lesson_material()
    evidence = dict(target='graph', chunk=1, quote=chunks[0]['snippet'], finding='原文说明概念定义，可验证节点表述')
    if bad == 'quote':
        evidence['quote'] = '一段没有出现在真实来源中的文字'
    if bad == 'target':
        evidence['target'] = 'invented-node'
    if bad == 'chunk':
        evidence['chunk'] = 9999
    if bad == 'missing':
        with pytest.raises(ValueError):
            online.Dimension(name='goal_coverage', points=20, reason='没有可核验的原文', evidence=[])
        return
    review = online.SemanticReview(dimensions=[dict(name=key, points=maximum, reason='按原文逐项检查',
        evidence=[] if bad == 'missing' else [evidence]) for key, maximum in online.RUBRIC.items()],
        critical_issues=[], missing_concepts=[], incorrect_relations=[], repair_instructions=[])
    monkeypatch.setattr(online, 'structured', lambda *args, **kwargs: review)
    plan = SimpleNamespace(scope='基础', assumed_background='入门', project_deliverables=[], checkpoints=[])
    with pytest.raises(ValueError, match='评分.*证据'):
        online.evaluate_graph('goal', plan, material, chunks, 1)


def test_github_token_is_confined_to_request_headers(monkeypatch):
    monkeypatch.setenv('GITHUB_TOKEN', 'test-private-token')
    captured = {}
    def download(url, **kwargs):
        captured.update(url=url, **kwargs)
        return url, b'{"items":[]}', 'application/json'
    monkeypatch.setattr(code, 'download', download)
    assert code.github_json('search/repositories', {'q': 'tutorial'}) == {'items': []}
    assert captured['headers']['Authorization'] == 'Bearer test-private-token'
    assert 'test-private-token' not in captured['url']


def test_polling_omits_full_code_without_mutating_audit_artifacts():
    from app.online_api import public_job
    artifact = {'started_at': 1, 'code_examples': {'accepted': [dict(repository='a/example', files=[
        dict(path='main.py', content='a large source file', sha256='hash')])]},
        'generation_sources': {'1': {'chunks': ['raw code']}}}
    visible = public_job(artifact)
    assert 'content' not in visible['code_examples']['accepted'][0]['files'][0]
    assert 'generation_sources' not in visible
    assert public_job(artifact, full=True)['code_examples']['accepted'][0]['files'][0]['content'] == 'a large source file'
    assert '1' in public_job(artifact, full=True)['generation_sources']


def test_github_rate_limit_is_reported_without_leaking_token(monkeypatch):
    import requests
    monkeypatch.setenv('GITHUB_TOKEN', 'private-test-token')
    def download(*args, **kwargs):
        response = requests.Response()
        response.status_code = 403
        raise requests.HTTPError('private-test-token', response=response)
    monkeypatch.setattr(code, 'download', download)
    with pytest.raises(code.GitHubAccessError, match='GitHub访问受限') as failure:
        code.github_json('search/repositories')
    assert 'private-test-token' not in str(failure.value)


@pytest.mark.parametrize('status,headers,body,expected', [
    (403, {'X-RateLimit-Remaining': '0', 'X-RateLimit-Reset': '1100'}, '', 1101),
    (429, {'Retry-After': '20'}, '', 1020),
    (403, {}, 'API rate limit exceeded', 1060),
    (403, {'Retry-After': 'Thu, 01 Jan 1970 00:17:00 GMT'}, '', 1020),
])
def test_rate_limit_has_retry_deadline(monkeypatch, status, headers, body, expected):
    import requests
    monkeypatch.setattr(code.time, 'time', lambda: 1000)
    def download(*args, **kwargs):
        response = requests.Response()
        response.status_code = status
        response.headers.update(headers)
        response._content = body.encode()
        raise requests.HTTPError(response=response)
    monkeypatch.setattr(code, 'download', download)
    with pytest.raises(code.GitHubRateLimit) as failure:
        code.github_json('search/repositories')
    assert failure.value.retry_at == expected


def setup_examples(monkeypatch):
    monkeypatch.setattr(code, 'structured', lambda *args, **kwargs: code.RepositoryQueries(queries=['one', 'two']))
    monkeypatch.setattr(code, 'github_json', lambda *args, **kwargs: {'items': [
        {'full_name': name} for name in ['a/one', 'b/two']]})


def qualified(name):
    return dict(repository=name, commit='sha', review={'score': 95}, files=[{'text_sha256': name}])


def test_second_limited_example_returns_first_without_waiting(monkeypatch):
    from unittest.mock import Mock
    setup_examples(monkeypatch)
    reader = Mock(side_effect=[qualified('a/one'), code.GitHubRateLimit(2000)])
    waiting = Mock(side_effect=AssertionError('不应等待第二个案例'))
    monkeypatch.setattr(code, 'read_example', reader)
    monkeypatch.setattr(code, 'wait_for_quota', waiting)
    artifacts = {}
    result = code.find_examples('goal', lambda *a: None, artifacts.__setitem__)
    assert len(result) == 1 and result[0]['repository'] == 'a/one'
    assert reader.call_count == 2 and not waiting.called
    assert artifacts['code_examples']['mode'] == 'single_rate_limited'


def test_first_limited_example_waits_and_retries_same_repository(monkeypatch):
    from unittest.mock import Mock
    setup_examples(monkeypatch)
    reader = Mock(side_effect=[code.GitHubRateLimit(2000), qualified('a/one'), qualified('b/two')])
    waiting = Mock()
    monkeypatch.setattr(code, 'read_example', reader)
    monkeypatch.setattr(code, 'wait_for_quota', waiting)
    result = code.find_examples('goal', lambda *a: None, lambda *a: None)
    assert len(result) == 2 and waiting.call_count == 1
    assert reader.call_args_list[0] == reader.call_args_list[1]


def test_rejected_repository_does_not_count_as_first_qualified_example(monkeypatch):
    from unittest.mock import Mock
    setup_examples(monkeypatch)
    reader = Mock(side_effect=[ValueError('案例不合格'), code.GitHubRateLimit(2000), qualified('b/two')])
    waiting = Mock()
    monkeypatch.setattr(code, 'read_example', reader)
    monkeypatch.setattr(code, 'wait_for_quota', waiting)
    with pytest.raises(ValueError, match='未找到两个'):
        code.find_examples('goal', lambda *a: None, lambda *a: None)
    assert waiting.call_count == 1 and reader.call_count == 3


def test_search_quota_waits_before_reading_any_example(monkeypatch):
    from unittest.mock import Mock
    setup_examples(monkeypatch)
    search = Mock(side_effect=[code.GitHubRateLimit(2000), {'items': [{'full_name': 'a/one'}, {'full_name': 'b/two'}]}])
    waiting = Mock()
    monkeypatch.setattr(code, 'github_json', search)
    monkeypatch.setattr(code, 'wait_for_quota', waiting)
    monkeypatch.setattr(code, 'read_example', lambda repository, goal: qualified(repository['full_name']))
    assert len(code.find_examples('goal', lambda *a: None, lambda *a: None)) == 2
    assert waiting.call_count == 1 and search.call_args_list[0] == search.call_args_list[1]


def test_wait_has_visible_state_and_sleeps_in_short_intervals(monkeypatch):
    clock = [1000]
    intervals, events, artifacts = [], [], {}
    monkeypatch.setattr(code.time, 'time', lambda: clock[0])
    def sleep(seconds):
        intervals.append(seconds)
        clock[0] += seconds
    monkeypatch.setattr(code.time, 'sleep', sleep)
    code.wait_for_quota(code.GitHubRateLimit(1071), lambda *args: events.append(args), artifacts.__setitem__)
    assert intervals == [30, 30, 11]
    assert events[0][0] == 'waiting_github' and events[-1][0] == 'searching'
    assert artifacts['github_wait'] is None


def test_single_example_workflow_cannot_cite_missing_second_example(monkeypatch, configured_pipeline):
    workflow = configured_pipeline[4].model_copy(deep=True)
    for block in workflow.blocks:
        block.code_evidence = block.code_evidence[:1]
    prompts = []
    def model(prompt, *args, **kwargs):
        prompts.append(prompt)
        return workflow
    monkeypatch.setattr(code, 'structured', model)
    examples = [{'files': [{'path': 'main.py', 'content': 'print(input_data)'}]}]
    assert code.synthesize('goal', examples) == workflow
    assert '不能编造第二例' in prompts[0]
    workflow.blocks[0].code_evidence[0].example = 2
    with pytest.raises(ValueError, match='不得编造额外案例'):
        code.synthesize('goal', examples)
