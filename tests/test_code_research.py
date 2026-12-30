from types import SimpleNamespace

import pytest

from app import code_research as code, graph_pipeline as pipeline, online_learning as online
from test_graph_repair import configured_pipeline
from test_online_learning import lesson_material

SUPPLEMENT = pipeline.supplement


def teaching_review(path='example.py', quote='return [int(value > 0) for value in data]', decision='accept'):
    return code.ExampleReview(decision=decision, goal_related=True, logic_clear=True,
        structure_complete=True, workflow_complete=decision == 'accept',
        reason='实际代码展示完整输入处理输出，适合用于解释教学逻辑',
        evidence=[dict(criterion=c, source_id=999 if quote.startswith('fabricated') else 1)
                  for c in ['logic','structure','workflow']])



def test_github_example_uses_commit_and_verified_code_quote(monkeypatch):
    calls = []
    def api(path, params=None):
        calls.append(path)
        if '/git/ref/heads/' in path:
            return {'object': {'sha': 'abc123'}}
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
        return teaching_review()
    monkeypatch.setattr(code, 'structured', model)
    result = code.read_example({'full_name': 'example/learning'}, '分类')
    assert result['commit'] == 'abc123' and result['review']['passed_requirements'] == 3
    assert downloads == ['https://raw.githubusercontent.com/example/learning/abc123/example.py']
    assert 'repos/example/learning/git/trees/abc123' in calls
    assert 'repos/example/learning/git/ref/heads/main' in calls
    assert not any('/commits/' in path for path in calls)
    assert result['files'][0]['content'] == text and result['files'][0]['sha256']


def test_search_metadata_avoids_redundant_repository_request(monkeypatch):
    from unittest.mock import Mock
    metadata = dict(full_name='example/learning', default_branch='main', license={'spdx_id': 'MIT'},
                    archived=False, fork=False)
    api = Mock(side_effect=ValueError('stop after resolving branch'))
    monkeypatch.setattr(code, 'github_json', api)
    with pytest.raises(ValueError, match='stop after resolving branch'):
        code.read_example(metadata, 'goal')
    api.assert_called_once_with('repos/example/learning/git/ref/heads/main')


def test_unreadable_files_are_filtered_before_model_selection(monkeypatch):
    entries = [dict(type='blob', path='huge.py', size=900000),
               dict(type='blob', path='small.py', size=200),
               dict(type='blob', path='node_modules/package/lib.py', size=200)]
    def api(path, params=None):
        return {'object': {'sha': 'abc'}} if '/git/ref/heads/' in path else {'tree': entries}
    monkeypatch.setattr(code, 'github_json', api)
    def model(prompt, context, schema, **kwargs):
        assert context['paths'] == ['small.py']
        assert context['file_sizes'] == {'small.py': 200}
        raise ValueError('selection reached')
    monkeypatch.setattr(code, 'structured', model)
    with pytest.raises(ValueError, match='selection reached'):
        code.read_example(dict(full_name='a/b', default_branch='main', license={'spdx_id':'MIT'},
                               archived=False, fork=False), 'goal')


def test_combined_character_budget_is_checked_after_decoding(monkeypatch):
    def api(path, params=None):
        return {'object': {'sha': 'abc'}} if '/git/ref/heads/' in path else {'tree': [
            dict(type='blob', path=name, size=25000) for name in ['a.py', 'b.py']]}
    monkeypatch.setattr(code, 'github_json', api)
    monkeypatch.setattr(code, 'structured', lambda *a, **k: code.FileSelection(paths=['a.py','b.py']))
    monkeypatch.setattr(code, 'read_code_file', lambda *a: ('https://example.com',b'x'*25000,'text/plain'))
    with pytest.raises(ValueError, match='48000'):
        code.read_example(dict(full_name='a/b', default_branch='main', license={'spdx_id':'MIT'},
                               archived=False, fork=False), 'goal')


def test_github_connections_are_reused_within_a_build_and_closed_afterwards(monkeypatch):
    from unittest.mock import MagicMock
    sessions = []
    def session():
        value = MagicMock()
        value.__enter__.return_value = value
        sessions.append(value)
        return value
    calls = []
    def download(url, **kwargs):
        calls.append(kwargs.get('session'))
        return url, b'{}', 'application/json'
    monkeypatch.setattr(code, 'Session', session)
    monkeypatch.setattr(code, 'download', download)
    with code.github_research_session():
        code.github_json('repos/a/b')
        with code.github_research_session():
            code.github_json('repos/a/b/git/trees/abc')
    with code.github_research_session():
        code.github_json('repos/c/d')
    assert len(sessions) == 2 and calls == [sessions[0], sessions[0], sessions[1]]
    assert all(value.__exit__.call_count == 1 for value in sessions)
    assert code._github_session.get() is None


@pytest.mark.parametrize('invalid_quote', [False, True])
def test_rejected_example_distinguishes_quality_from_unverified_evidence(monkeypatch, invalid_quote):
    metadata = dict(full_name='example/learning', default_branch='main', license={'spdx_id': 'MIT'},
                    archived=False, fork=False)
    def api(path, params=None):
        if '/git/ref/heads/' in path:
            return {'object': {'sha': 'abc123'}}
        return {'tree': [dict(type='blob', path='example.py', size=200)]}
    monkeypatch.setattr(code, 'github_json', api)
    text = 'def classify(data):\n    return [int(value > 0) for value in data]\n' * 3
    monkeypatch.setattr(code, 'read_code_file', lambda *a: ('https://example.com/file', text.encode(), 'text/plain'))
    def model(prompt, context, schema, **kwargs):
        if schema is code.FileSelection:
            assert '同一个独立案例' in prompt
            return schema(paths=['example.py'])
        return teaching_review(decision='reject', quote='fabricated source quote' if invalid_quote else 'return [int(value > 0) for value in data]')
    monkeypatch.setattr(code, 'structured', model)
    expected = '评分证据无效' if invalid_quote else '教学代码未通过'
    with pytest.raises(ValueError, match=expected):
        code.read_example(metadata, 'goal')


def test_network_failure_retries_and_reports_actionable_error_without_credentials(monkeypatch):
    import requests
    from unittest.mock import Mock
    monkeypatch.setenv('GITHUB_TOKEN', 'test-secret-token')
    downloader = Mock(side_effect=requests.ConnectionError('proxy password=test-secret-token'))
    monkeypatch.setattr(code, 'download', downloader)
    monkeypatch.setattr(code.time, 'sleep', lambda seconds: None)
    with pytest.raises(code.GitHubNetworkError, match='api.github.com') as failure:
        code.github_json('rate_limit')
    assert downloader.call_count == 3
    assert 'HTTPS_PROXY' in str(failure.value) and 'test-secret-token' not in str(failure.value)


def test_raw_host_failure_uses_official_contents_api_at_same_commit(monkeypatch):
    import requests
    monkeypatch.setenv('GITHUB_TOKEN', 'test-secret-token')
    monkeypatch.setattr(code.time, 'sleep', lambda seconds: None)
    calls = []
    def download(url, **kwargs):
        calls.append((url, kwargs))
        if url.startswith('https://raw.githubusercontent.com/'):
            assert 'Authorization' not in kwargs.get('headers', {})
            raise requests.Timeout('raw host unreachable')
        assert kwargs['headers']['Authorization'] == 'Bearer test-secret-token'
        assert kwargs['headers']['Accept'] == 'application/vnd.github.raw+json'
        return url, b'verified source bytes', 'text/plain'
    monkeypatch.setattr(code, 'download', download)
    final, body, _ = code.read_code_file('owner/repo', 'abc123', 'folder/my file.py')
    assert final == 'https://api.github.com/repos/owner/repo/contents/folder/my%20file.py?ref=abc123'
    assert body == b'verified source bytes' and len(calls) == 2
    assert [options['read_timeout'] for _, options in calls] == [6, 8]


def test_search_quota_falls_back_to_github_html_discovery(monkeypatch):
    def api(path, params=None):
        raise code.GitHubRateLimit(2001, 'search')
    monkeypatch.setattr(code, 'github_json', api)
    monkeypatch.setattr(code, 'github_download', lambda url, **kwargs: (url, b'''
        <html><a href="/good/repo">good/repo</a><a href="/topics/pytorch">pytorch</a>
        <a href="/search/advanced">advanced</a>
        <a href="/another/project">another/project</a></html>''', 'text/html'))
    result = code.search_github_repositories('pytorch mnist', per_page=6)
    assert [item['full_name'] for item in result['items']] == ['good/repo', 'another/project']
    assert result['discovery'] == 'github_html_search'
    assert result['search_quota_retry_at'] == 2001


@pytest.mark.parametrize('kind', ['network', 'http', 'content_type', 'empty_html'])
def test_unavailable_html_discovery_preserves_api_quota_deadline(monkeypatch, kind):
    failure = code.GitHubRateLimit(2001, 'search')
    def api(*args, **kwargs):
        raise failure
    def download(*args, **kwargs):
        if kind == 'content_type':
            return 'https://github.com/search', b'{}', 'application/json'
        if kind == 'empty_html':
            return 'https://github.com/search', b'<html><body></body></html>', 'text/html'
        if kind == 'http':
            raise code.HTTPError('Service unavailable')
        raise code.GitHubNetworkError('HTML discovery host unavailable')
    monkeypatch.setattr(code, 'github_json', api)
    monkeypatch.setattr(code, 'github_download', download)
    with pytest.raises(code.GitHubRateLimit) as result:
        code.search_github_repositories('text processing')
    assert result.value is failure and result.value.retry_at == 2001


def test_repository_search_uses_query_matching_instead_of_forcing_popular_frameworks(monkeypatch):
    calls = []
    def api(path, params=None):
        calls.append((path, params))
        return {'items': []}
    monkeypatch.setattr(code, 'github_json', api)
    code.search_github_repositories('small tutorial language:Python')
    assert calls == [('search/repositories', {'q':'small tutorial language:Python', 'per_page':6})]


def test_search_fallback_does_not_hide_core_quota(monkeypatch):
    monkeypatch.setattr(code, 'github_json', lambda *args, **kwargs: (_ for _ in ()).throw(
        code.GitHubRateLimit(2000, 'core')))
    monkeypatch.setattr(code, 'github_download', lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError('only search quota may use the HTML fallback')))
    with pytest.raises(code.GitHubRateLimit):
        code.search_github_repositories('pytorch mnist')


def test_quota_retry_resumes_failed_download_without_restarting_repository(monkeypatch):
    import requests
    from unittest.mock import Mock
    setup_examples(monkeypatch)
    # Exercise actual GitHub downloads inside the existing repository operation.
    downloads, reads = [], []
    limited_once = [False]
    def download(url, **kwargs):
        downloads.append(url)
        if url.endswith('/tree') and not limited_once[0]:
            limited_once[0] = True
            response = requests.Response()
            response.status_code = 429
            response._content = b'throttled'
            raise requests.HTTPError(response=response)
        return url, b'{}', 'application/json'
    def read(repository, goal):
        name = repository['full_name']
        reads.append(name)
        code.github_download('https://api.github.com/repos/' + name + '/metadata')
        code.github_download('https://api.github.com/repos/' + name + '/tree')
        return qualified(name)
    monkeypatch.setattr(code, 'download', download)
    monkeypatch.setattr(code, 'read_example', read)
    waiting = Mock()
    monkeypatch.setattr(code, 'wait_for_quota', waiting)
    assert len(code.find_examples('goal', lambda *a: None, lambda *a: None)) == 2
    assert reads == ['a/one', 'b/two'] and waiting.call_count == 1
    assert downloads.count('https://api.github.com/repos/a/one/metadata') == 1
    assert downloads.count('https://api.github.com/repos/a/one/tree') == 2
    assert code._quota_handler.get() is None


def test_two_examples_must_not_reuse_identical_code(monkeypatch):
    monkeypatch.setattr(code, 'precheck_repository', lambda repo: repo)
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


def test_example_search_reports_current_phase_and_preserves_exhaustion_details(monkeypatch):
    setup_examples(monkeypatch)
    def read(repository, goal):
        code.example_progress('reviewing_code', repository['full_name'], '审查案例', file_count=2)
        raise ValueError('quality below threshold')
    monkeypatch.setattr(code, 'read_example', read)
    events, artifacts = [], {}
    with pytest.raises(code.ExampleSearchExhausted, match='实际读取2例'):
        code.find_examples('goal', lambda *args: events.append(args), artifacts.__setitem__)
    phases = [args[2]['phase'] for args in events if len(args) > 2 and 'phase' in args[2]]
    assert phases == ['prechecking', 'starting', 'reviewing_code', 'rejected'] * 2
    assert artifacts['code_examples']['mode'] == 'exhausted'
    assert artifacts['retrieval_stats']['case_attempted_count'] == 2
    assert len(artifacts['code_examples']['rejected']) == 2
    assert all(row['seconds'] >= 0 for row in artifacts['code_examples']['rejected'])
    assert code._example_progress.get() is None


def workflow_selection(workflow):
    payload = workflow.model_dump()
    for block in payload['blocks']:
        block['code_evidence'] = [{'example': ref['example'], 'source_id': 1} for ref in block['code_evidence']]
    return code.WorkflowSelection.model_validate(payload)


def test_workflow_requires_two_real_line_references(monkeypatch, configured_pipeline):
    workflow = workflow_selection(configured_pipeline[4])
    examples = [{'files': [{'path': 'main.py', 'content': 'print(input_data)'}]} for _ in range(2)]
    monkeypatch.setattr(code, 'structured', lambda *args, **kwargs: workflow)
    assert code.synthesize('goal', examples).blocks[0].code_evidence[1].quote == 'print(input_data)'
    workflow.blocks[0].code_evidence[1].source_id = 999
    with pytest.raises(ValueError, match='片段越界'):
        code.synthesize('goal', examples)
    workflow.blocks[0].code_evidence[1].source_id = 1
    workflow.blocks[1].depends_on = ['absent-block']
    with pytest.raises(ValueError, match='依赖不存在'):
        code.synthesize('goal', examples)


def test_workflow_fragment_lines_and_retry_feedback(monkeypatch, configured_pipeline):
    selected = workflow_selection(configured_pipeline[4])
    calls = []
    def choose(prompt, context, schema, **options):
        calls.append(list(context['validation_errors']))
        output = selected.model_copy(deep=True)
        if len(calls) == 1:
            output.blocks[0].code_evidence[1].source_id = 999
        return output
    monkeypatch.setattr(code, 'structured', choose)
    text = 'print(input_data)' + chr(10)
    workflow = code.synthesize('goal', [{'files': [{'path': '入口.py', 'content': text}]} for _ in range(2)])
    assert len(calls) == 2 and '片段越界' in calls[1][0]
    for block in workflow.blocks:
        for ref in block.code_evidence:
            assert ref.path == '入口.py' and ref.start_line == ref.end_line == 1
            assert ref.quote == text.rstrip()


def test_supplement_searches_every_workflow_block(monkeypatch, configured_pipeline):
    workflow = configured_pipeline[4]
    searches = []
    def search(query):
        searches.append(query)
        return [dict(url='https://docs.python.org/' + str(len(searches)), title='教学资料')]
    monkeypatch.setattr(pipeline, 'search_web', search)
    monkeypatch.setattr(pipeline, 'read_page', lambda url: dict(url=url, text='真实原文', authority='recognized_primary'))
    def review(goal, plan, pages):
        assert '为流程块' in goal
        assert len(plan.essential_concepts) <= 3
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


def test_supplement_prefers_actual_search_over_broad_directory(monkeypatch, configured_pipeline):
    workflow = configured_pipeline[4].model_copy(deep=True)
    workflow.blocks = workflow.blocks[:1]
    def search(query):
        return [{'url': 'https://docs.python.org/fallback/' + str(i), 'discovery': 'curated_primary_directory'} for i in range(4)] + [
            {'url': 'https://docs.python.org/specific', 'discovery': 'bing_rss'}]
    monkeypatch.setattr(pipeline, 'search_web', search)
    reads = []
    def read(url):
        reads.append(url)
        return dict(url=url, text='真实原文', authority='recognized_primary')
    monkeypatch.setattr(pipeline, 'read_page', read)
    def review(goal, plan, pages):
        url = next(iter(pages))
        assert url.endswith('/specific')
        return [dict(url=url, snippet='原文原理', source_sha256='sha')], {'accepted': [dict(url=url, sha256='sha', score=90, exact_quotes=True, authority='recognized_primary')]}
    monkeypatch.setattr(online, 'review_sources', review)
    _, plan, _ = __import__('test_project_path').sample(False)
    SUPPLEMENT('总体目标', plan, workflow, lambda *a: None, lambda *a: None, [], {}, {}, [])
    assert reads[0].endswith('/specific')


@pytest.mark.parametrize('admitted', [True, False])
def test_supplement_follows_missing_topics_once(monkeypatch, configured_pipeline, admitted):
    from unittest.mock import Mock
    workflow = configured_pipeline[4].model_copy(deep=True)
    workflow.blocks = workflow.blocks[:1]
    monkeypatch.setattr(pipeline, 'search_web', lambda *a: [{'url': 'https://docs.python.org/basic'}])
    basic = dict(url='https://docs.python.org/basic', authority='recognized_primary', text='正文')
    monkeypatch.setattr(pipeline, 'read_page', lambda *a: basic)
    specific = dict(url='https://docs.python.org/specific', authority='recognized_primary', text='具体原理')
    collector = Mock(return_value={specific['url']: specific})
    monkeypatch.setattr(online, 'collect_sources', collector)
    empty = ([], {'accepted': [], 'missing_topics': ['缺少变换原理']})
    accepted = dict(url=specific['url'], score=90, exact_quotes=True, authority='recognized_primary', sha256='sha')
    success = ([dict(url=specific['url'], snippet='原理说明', source_sha256='sha')], {'accepted': [accepted]})
    reviewer = Mock(side_effect=[empty, success if admitted else empty])
    monkeypatch.setattr(online, 'review_sources', reviewer)
    _, plan, _ = __import__('test_project_path').sample(False)
    if admitted:
        assert SUPPLEMENT('目标', plan, workflow, lambda *a: None, lambda *a: None, [], {}, {}, [])
    else:
        with pytest.raises(pipeline.SourceSupplementError, match='定向补查后'):
            SUPPLEMENT('目标', plan, workflow, lambda *a: None, lambda *a: None, [], {}, {}, [])
    assert collector.call_count == 1 and reviewer.call_count == 2
    assert collector.call_args.kwargs['feedback'] == ['缺少变换原理']


def test_lower_score_project_review_reaches_real_bank_and_block_coverage(monkeypatch, configured_pipeline):
    workflow = configured_pipeline[4].model_copy(deep=True)
    workflow.blocks = workflow.blocks[:1]
    url = 'https://docs.python.org/local-definition'
    monkeypatch.setattr(pipeline, 'search_web', lambda *a: [dict(url=url)])
    page = dict(url=url, title='局部定义', text='A precise local definition with a concrete example. ' * 20,
                authority='recognized_primary', sha256='source-hash')
    monkeypatch.setattr(pipeline, 'read_page', lambda *a: page)
    monkeypatch.setattr(online, 'structured', lambda *a, **k: online.SourceSelection(
        reviews=[dict(url=url, teaching_role='局部必要定义', relevance=22, instructional_depth=14, verifiability=14,
                      rationale='直接解释一个局部定义', excerpt_ids=[1])], missing_topics=[], coverage_reason='局部原文充分',
        coverage_score=40, foundations_score=25, project_alignment_score=20))
    monkeypatch.setattr(online, 'collect_sources', lambda *a, **k: pytest.fail('admitted evidence needs no further collection'))
    _, plan, _ = __import__('test_project_path').sample(False)
    bank, accepted, artifacts = [], {}, {}
    result = SUPPLEMENT('当前目标', plan, workflow, lambda *a: None, artifacts.__setitem__, bank, accepted, {}, [])
    assert accepted[url]['score'] == 65 and bank
    assert result[0]['urls'] == [url] and not result[0]['supplemented']
    assert artifacts['source_review']['passed']


@pytest.mark.parametrize('invalid_hash', [False, True])
def test_supplement_uses_actual_admission_and_remaining_gaps(monkeypatch, configured_pipeline, invalid_hash):
    from unittest.mock import Mock
    workflow = configured_pipeline[4].model_copy(deep=True)
    workflow.blocks = workflow.blocks[:1]
    url = 'https://docs.python.org/definition'
    page = dict(url=url, text='真实定义', authority='recognized_primary')
    monkeypatch.setattr(pipeline, 'search_web', lambda *a: [dict(url=url)])
    monkeypatch.setattr(pipeline, 'read_page', lambda *a: page)
    chunk = dict(url=url, snippet='真实定义', source_sha256='correct')
    record = dict(url=url, score=90, exact_quotes=True, authority='recognized_primary', sha256='wrong' if invalid_hash else 'correct')
    first = ([chunk], dict(accepted=[record], missing_topics=[] if invalid_hash else ['尚缺必要机制']))
    second = ([chunk], dict(accepted=[{**record, 'sha256': 'correct'}], missing_topics=[]))
    monkeypatch.setattr(online, 'review_sources', Mock(side_effect=[first, second]))
    collector = Mock(return_value={url: page})
    monkeypatch.setattr(online, 'collect_sources', collector)
    _, plan, _ = __import__('test_project_path').sample(False)
    result = SUPPLEMENT('当前目标', plan, workflow, lambda *a: None, lambda *a: None, [], {}, {}, [])
    assert collector.call_count == 1 and result[0]['supplemented']
    assert result[0]['urls'] == [url]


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
    (403, {'X-RateLimit-Remaining': '0', 'X-RateLimit-Reset': '900'}, '', 1060),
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
    monkeypatch.setattr(code, 'precheck_repository', lambda repo: repo)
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
    result = code.find_examples('goal', lambda *a: None, lambda *a: None)
    assert len(result) == 1 and result.mode == 'single_candidate_exhausted'
    assert waiting.call_count == 1 and reader.call_count == 3


def test_search_quota_waits_before_reading_any_example(monkeypatch):
    from unittest.mock import Mock
    setup_examples(monkeypatch)
    search = Mock(side_effect=[code.GitHubRateLimit(2000), {'items': [{'full_name': 'a/one'}, {'full_name': 'b/two'}]}, {'items': []}])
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
    workflow = workflow_selection(workflow)
    prompts = []
    def model(prompt, *args, **kwargs):
        prompts.append(prompt)
        return workflow
    monkeypatch.setattr(code, 'structured', model)
    examples = [{'files': [{'path': 'main.py', 'content': 'print(input_data)'}]}]
    assert code.synthesize('goal', examples).blocks[0].code_evidence[0].example == 1
    assert '不能编造第二例' in prompts[0]
    workflow.blocks[0].code_evidence[0].example = 2
    with pytest.raises(ValueError, match='片段越界'):
        code.synthesize('goal', examples)
