import io
import json

import pytest

from app import code_research as code, code_sources as sources, model, online_learning as online
from app import research_budget as budgets
from app.online_api import public_job
from app import web_sources
from types import SimpleNamespace

BODY = 'def transform(items):\n    return [str(item).strip() for item in items]\n' * 3


def metadata(name='owner/example'):
    return dict(full_name=name, default_branch='main', license={'spdx_id': 'MIT'}, archived=False, fork=False)


def test_original_paper_pdf_provides_complete_text_and_source_hash(monkeypatch):
    raw = b'pdf-source-bytes'
    url = 'https://arxiv.org/pdf/1703.05175'
    text = 'Prototype is the mean of support embeddings. ' * 20
    monkeypatch.setattr(web_sources, 'download', lambda *a, **k: (url, raw, 'application/pdf'))
    monkeypatch.setattr(web_sources, 'PdfReader', lambda stream: SimpleNamespace(
        is_encrypted=False, metadata={'/Title': 'Research paper'},
        pages=[SimpleNamespace(extract_text=lambda: text)]))
    page = web_sources.read_page(url)
    assert page['text'] == text.strip() and page['title'] == 'Research paper'
    assert page['authority'] == 'recognized_primary'
    assert page['sha256'] == __import__('hashlib').sha256(raw).hexdigest()


def test_paper_pdf_over_reading_budget_is_explicitly_rejected(monkeypatch):
    monkeypatch.setattr(web_sources, 'download', lambda *a, **k: ('https://arxiv.org/pdf/1', b'pdf', 'application/pdf'))
    monkeypatch.setattr(web_sources, 'PdfReader', lambda stream: SimpleNamespace(is_encrypted=False, pages=[None] * 41))
    with pytest.raises(ValueError, match='40页'):
        web_sources.read_page('https://arxiv.org/pdf/1')


def review(decision='accept', path='main.py', **kwargs):
    fields = dict(decision=decision, goal_related=True, logic_clear=True, structure_complete=True,
                  workflow_complete=decision == 'accept', reason='代码输入、转换及输出链路明确，可以用于讲解处理流程',
                  evidence=[dict(criterion=c, source_id=1) for c in ['logic', 'structure', 'workflow']])
    fields.update(kwargs)
    return code.ExampleReview(**fields)


def configure_reader(monkeypatch, raw_files):
    def api(path, params=None):
        if '/git/ref/heads/' in path:
            return {'object': {'sha': 'fixed-commit'}}
        return {'tree': [dict(type='blob', path=p, size=len(raw)) for p, raw in raw_files.items()]}
    monkeypatch.setattr(code, 'github_json', api)
    reads = []
    def read(name, commit, path):
        reads.append((commit, path))
        return 'https://raw.githubusercontent.com/owner/example/' + commit + '/' + path, raw_files[path], 'text/plain'
    monkeypatch.setattr(code, 'read_code_file', read)
    return reads


def test_large_notebook_outputs_do_not_disqualify_small_complete_code():
    raw = json.dumps({'cells': [
        {'cell_type': 'markdown', 'source': ['教学输入与输出说明']},
        {'cell_type': 'code', 'source': [BODY], 'outputs': [{'data': {'image/png': 'x' * 1_400_000}}]},
        {'cell_type': 'code', 'source': ['print(transform([" a "]))']},
    ]}, ensure_ascii=False).encode()
    assert len(raw) > 120000
    source, notes = sources.source_view('tutorial.ipynb', raw, 'https://example.com/fixed/tutorial.ipynb')
    assert source['content'] == BODY + '\n\nprint(transform([" a "]))'
    assert notes['content'] == '教学输入与输出说明'
    assert source['line_numbering'] == 'joined_code_cells'
    assert source['sha256'] != source['text_sha256']
    lines = source['content'].split('\n')
    assert lines[source['cell_map'][1]['start_line'] - 1] == 'print(transform([" a "]))'
    assert 'outputs' not in source and 'image/png' not in str(source)


def test_unicode_source_budget_counts_characters_instead_of_bytes():
    raw = ('# 文本处理\n' * 3500).encode()
    assert len(raw) > 28000
    source, _ = sources.source_view('example.py', raw, 'https://example.com/file')
    assert len(source['content']) < 28000


def test_short_entry_and_empty_cells_keep_correct_notebook_lines():
    raw = json.dumps({'cells': [{'cell_type': 'code', 'source': text}
                                for text in ['from demo import run\n', '', 'run()']]}).encode()
    source, _ = sources.source_view('demo.ipynb', raw, 'https://example.com/demo.ipynb')
    assert source['content'].split('\n')[source['cell_map'][-1]['start_line'] - 1] == 'run()'
    assert source['cell_map'][-1]['end_line'] == 6


@pytest.mark.parametrize('bad', [[], {'cells': [None]}, {'cells': [{'source': [None]}]}])
def test_malformed_notebook_is_a_candidate_error(bad):
    with pytest.raises(ValueError, match='Notebook'):
        sources.source_view('demo.ipynb', json.dumps(bad).encode(), 'https://example.com/demo.ipynb')


def test_clear_teaching_flow_passes_without_readme_or_deployment(monkeypatch):
    configure_reader(monkeypatch, {'main.py': BODY.encode()})
    def call(prompt, context, schema, **kwargs):
        if schema is code.FileSelection:
            return schema(paths=['main.py'])
        assert '不构成拒绝理由' in prompt and '无数字评分门槛' in prompt
        assert context['documentation'] == []
        return review()
    monkeypatch.setattr(code, 'structured', call)
    result = code.read_example(metadata(), '讲解文本转换过程')
    assert result['review']['passed_requirements'] == 3
    assert result['review']['standard'] == code.EXAMPLE_STANDARD
    assert 'score' not in result['review']


@pytest.mark.parametrize('problem', ['unknown_id', 'missing_criterion', 'false_check'])
def test_case_acceptance_requires_valid_source_ids_and_all_three_checks(monkeypatch, problem):
    configure_reader(monkeypatch, {'main.py': BODY.encode()})
    def call(prompt, context, schema, **kwargs):
        if schema is code.FileSelection:
            return schema(paths=['main.py'])
        if problem == 'unknown_id':
            return review(evidence=[dict(criterion=c, source_id=999) for c in ['logic','structure','workflow']])
        if problem == 'missing_criterion':
            return review(evidence=[dict(criterion='logic', source_id=1)])
        return review(logic_clear=False)
    monkeypatch.setattr(code, 'structured', call)
    with pytest.raises(code.ExampleRejected) as failure:
        code.read_example(metadata(), '教学目标')
    assert failure.value.category == 'evidence_invalid'


def test_program_fragments_cover_all_code_and_resolve_exact_lines():
    body = ('def step():\n    return 12345\n\n' * 35) + ('#' * 1500) + '\nprint(step())\n'
    fragments = sources.evidence_fragments([{'path':'main.py','content':body}])
    assert ''.join(row['quote'] for row in fragments) == body
    assert [row['source_id'] for row in fragments] == list(range(1,len(fragments)+1))
    lines = body.splitlines()
    for row in fragments:
        assert len(row['quote']) <= 600
        assert row['quote'].rstrip('\n') in '\n'.join(lines[row['start_line']-1:row['end_line']])


def test_license_null_is_checked_at_fixed_commit_and_classified(monkeypatch):
    calls=[]
    def api(path, params=None):
        calls.append((path,params))
        if '/git/ref/heads/' in path:
            return {'object':{'sha':'fixed'}}
        return {'license':{'spdx_id':'MIT'},'path':'LICENSE','sha':'license-blob'}
    monkeypatch.setattr(code,'github_json',api)
    repo=metadata();repo['license']=None
    result=code.precheck_repository(repo)
    assert result['_commit']=='fixed' and result['license']['spdx_id']=='MIT'
    assert calls[-1]==('repos/owner/example/license',{'ref':'fixed'})
    monkeypatch.setattr(code,'github_json',lambda path,params=None: {'object':{'sha':'fixed'}} if '/git/ref/heads/' in path else {'license':None})
    with pytest.raises(code.ExampleRejected) as failure:
        code.precheck_repository(repo)
    assert failure.value.category=='license_unresolved'


def test_readme_and_notebook_markdown_are_available_but_not_code_evidence(monkeypatch):
    notebook = json.dumps({'cells': [{'cell_type':'code','source':[BODY]},
                                   {'cell_type':'markdown','source':['调用示例的文字说明']}]}).encode()
    reads = configure_reader(monkeypatch, {'README.md': b'Project overview', 'demo/tutorial.ipynb': notebook,
                                         'demo/README.md': b'Tutorial input output',
                                         'unrelated/README.md': b'UNRELATED', 'requirements.txt': b'example-lib'})
    def call(prompt, context, schema, **kwargs):
        if schema is code.FileSelection:
            assert context['documentation'][0]['content'] == 'Project overview'
            return schema(paths=['demo/tutorial.ipynb'])
        assert {doc['path'] for doc in context['documentation']} == {
            'README.md','demo/README.md','requirements.txt','demo/tutorial.ipynb'}
        assert 'UNRELATED' not in str(context['documentation'])
        return review(path='demo/tutorial.ipynb')
    monkeypatch.setattr(code, 'structured', call)
    result = code.read_example(metadata(), '讲解处理流程')
    assert all(commit == 'fixed-commit' for commit, _ in reads)
    assert any(doc['line_numbering'] == 'notebook_markdown' for doc in result['documentation'])


def test_missing_entry_is_supplemented_once_and_original_evidence_retained(monkeypatch):
    configure_reader(monkeypatch, {'core.py':BODY.encode(), 'entry.py':BODY.encode()})
    attempts = []
    def call(prompt, context, schema, **kwargs):
        if schema is code.FileSelection:
            return schema(paths=['core.py'])
        attempts.append(list(dict.fromkeys(f['path'] for f in context['code_fragments'])))
        if len(attempts) == 1:
            return review('needs_evidence', path='core.py', additional_paths=['entry.py'])
        return review(path='entry.py')
    monkeypatch.setattr(code, 'structured', call)
    saved = {}
    state = {'save':saved.__setitem__, 'evidence':{}, 'stats':{'reviewed_count':0, 'supplement_count':0}}
    token = code._retrieval_state.set(state)
    try:
        result = code.read_example(metadata(), '教学目标')
    finally:
        code._retrieval_state.reset(token)
    assert attempts == [['core.py'], ['core.py','entry.py']]
    assert state['stats'] == {'reviewed_count':1,'supplement_count':1}
    record = saved['case_evidence']['owner/example']
    assert len(record['reviews']) == 2
    assert record['selection_history'][0]['files'][0]['content'] == BODY
    assert len(result['files']) == 2


def test_repeated_missing_evidence_stops_without_unbounded_supplements(monkeypatch):
    configure_reader(monkeypatch, {'core.py':BODY.encode(), 'entry.py':BODY.encode()})
    calls = []
    def call(prompt, context, schema, **kwargs):
        if schema is code.FileSelection:
            return schema(paths=['core.py'])
        calls.append(1)
        return review('needs_evidence', path='core.py', additional_paths=['entry.py'])
    monkeypatch.setattr(code, 'structured', call)
    with pytest.raises(code.ExampleRejected) as failure:
        code.read_example(metadata(), '教学目标')
    assert failure.value.category == 'evidence_incomplete' and len(calls) == 2


def test_four_initial_files_can_add_two_required_dependencies(monkeypatch):
    paths = ['main.py', 'loader.py', 'model.py', 'helpers.py', 'base_model.py', 'base_loader.py']
    reads = configure_reader(monkeypatch, {path: BODY.encode() for path in paths})
    calls = []
    def call(prompt, context, schema, **kwargs):
        if schema is code.FileSelection:
            return schema(paths=paths[:4])
        calls.append(context)
        if len(calls) == 1:
            return review('needs_evidence', additional_paths=paths[4:])
        assert {f['path'] for f in context['code_fragments']} == set(paths)
        return review()
    monkeypatch.setattr(code, 'structured', call)
    result = code.read_example(metadata(), '讲解文本转换过程')
    assert len(result['files']) == 6 and len(calls) == 2
    assert [path for _, path in reads] == paths


def test_supplement_still_enforces_combined_character_budget(monkeypatch):
    paths = ['main.py', 'loader.py', 'model.py', 'helpers.py', 'base_model.py', 'base_loader.py']
    configure_reader(monkeypatch, {path: (BODY * 40).encode() for path in paths})
    def call(prompt, context, schema, **kwargs):
        if schema is code.FileSelection:
            return schema(paths=paths[:4])
        return review('needs_evidence', additional_paths=paths[4:])
    monkeypatch.setattr(code, 'structured', call)
    with pytest.raises(code.ExampleRejected, match='48000字符'):
        code.read_example(metadata(), '讲解文本转换过程')


def test_all_queries_are_discovered_and_license_failures_do_not_consume_code_budget(monkeypatch):
    monkeypatch.setattr(code, 'structured', lambda *a, **k: code.RepositoryQueries(queries=['one','two','three']))
    searches, reads = [], []
    def search(query, per_page=12):
        key=query.split()[0]
        searches.append(key)
        names = [f'bad/{i}' for i in range(6)] + ['good/one'] if key == 'one' else ['good/two']
        return {'items':[metadata(name) for name in names]}
    monkeypatch.setattr(code, 'search_github_repositories', search)
    def precheck(repo):
        if repo['full_name'].startswith('bad/'):
            raise code.ExampleRejected('license_unresolved','许可待核验')
        return repo
    monkeypatch.setattr(code, 'precheck_repository', precheck)
    def read(repo, goal):
        assert searches == ['one','two','three']
        name=repo['full_name'];reads.append(name)
        return dict(repository=name,commit='sha',review={'standard':code.EXAMPLE_STANDARD},files=[{'text_sha256':name}])
    monkeypatch.setattr(code, 'read_example', read)
    saved={}
    assert len(code.find_examples('目标',lambda *a:None,saved.__setitem__)) == 2
    assert saved['retrieval_stats']['case_attempted_count'] == 2
    assert saved['retrieval_stats']['prechecked_count'] == 8
    assert len(saved['code_examples']['rejected']) == 6
    assert all(s['status'] == 'completed' for s in saved['github_search']['searches'])


def test_candidate_shortfall_expands_once_and_keeps_accepted_example(monkeypatch):
    model_calls, search_calls, read_calls = [], [], []
    def generate(prompt, context, schema, **kwargs):
        model_calls.append(context)
        return code.RepositoryQueries(queries=['initial one', 'initial two'] if len(model_calls) == 1 else ['broader one', 'broader two'])
    def search(query, per_page):
        search_calls.append(query)
        if query.startswith('broader'):
            assert 'license:mit' in query
            return {'items': [metadata('good/two'), metadata('bad/license')]}
        return {'items': [metadata('good/one'), metadata('bad/license')]}
    def precheck(repo):
        if repo['full_name'] == 'bad/license':
            raise code.ExampleRejected('license_unresolved', '无法确认许可')
        return repo
    def read(repo, goal):
        name = repo['full_name']; read_calls.append(name)
        return dict(repository=name, commit='sha', files=[dict(text_sha256=name)])
    monkeypatch.setattr(code, 'structured', generate)
    monkeypatch.setattr(code, 'search_github_repositories', search)
    monkeypatch.setattr(code, 'precheck_repository', precheck)
    monkeypatch.setattr(code, 'read_example', read)
    artifacts = {}
    result = code.find_examples('整理文本并检查结果', lambda *a: None, artifacts.__setitem__)
    assert len(result) == 2 and read_calls == ['good/one', 'good/two']
    assert len(model_calls) == 2 and len(search_calls) == 4
    assert model_calls[1]['rejections'][0]['category'] == 'license_unresolved'
    assert model_calls[1]['accepted_repositories'] == ['good/one']
    assert artifacts['code_examples']['mode'] == 'dual'
    assert artifacts['retrieval_stats']['prechecked_count'] == 3


def test_bounded_exhaustion_can_use_one_qualified_example_without_claiming_rate_limit(monkeypatch):
    monkeypatch.setattr(code, 'structured', lambda *a, **k: code.RepositoryQueries(queries=['one', 'two']))
    monkeypatch.setattr(code, 'search_github_repositories', lambda *a, **k: {'items': [metadata()]})
    monkeypatch.setattr(code, 'precheck_repository', lambda repo: repo)
    reader_calls = []
    def read(repo, goal):
        reader_calls.append(repo['full_name'])
        return dict(repository=repo['full_name'], files=[dict(text_sha256='unique')])
    monkeypatch.setattr(code, 'read_example', read)
    artifacts = {}
    result = code.find_examples('整理文本并检查结果', lambda *a: None, artifacts.__setitem__)
    assert len(result) == 1 and reader_calls == ['owner/example']
    assert result.mode == artifacts['code_examples']['mode'] == 'single_candidate_exhausted'
    assert 'failure' not in artifacts and len(artifacts['github_search']['searches']) == 4


def test_supplemental_search_quota_keeps_previously_accepted_example(monkeypatch):
    monkeypatch.setattr(code, 'structured', lambda *a, **k: code.RepositoryQueries(queries=['one', 'two']))
    def search(query, per_page):
        if 'license:mit' in query:
            raise code.GitHubRateLimit(2001, 'search')
        return {'items': [metadata()]}
    monkeypatch.setattr(code, 'search_github_repositories', search)
    monkeypatch.setattr(code, 'precheck_repository', lambda repo: repo)
    monkeypatch.setattr(code, 'read_example', lambda repo, goal: dict(repository=repo['full_name'], files=[dict(text_sha256='unique')]))
    artifacts = {}
    result = code.find_examples('整理文本并检查结果', lambda *a: None, artifacts.__setitem__)
    assert len(result) == 1 and result.mode == 'single_rate_limited'
    assert artifacts['code_examples']['mode'] == 'single_rate_limited'
    assert artifacts['github_wait'] is None


def test_known_licenses_avoid_unnecessary_core_requests_and_keep_fallbacks(monkeypatch):
    monkeypatch.setattr(code, 'structured', lambda *a, **k: code.RepositoryQueries(queries=['one', 'two']))
    unknown = {**metadata('owner/unknown'), 'license': None}
    def search(query, per_page):
        return {'items': [unknown, metadata('owner/' + query.split()[0])]}
    monkeypatch.setattr(code, 'search_github_repositories', search)
    monkeypatch.setattr(code, 'read_example', lambda repo, goal: {
        'repository': repo['full_name'], 'files': [{'text_sha256': repo['full_name']}]})
    calls = []
    def api(path, params=None):
        calls.append(path)
        return {'object': {'sha': 'fixed'}} if '/git/ref/' in path else {'license': {'spdx_id': 'MIT'}}
    monkeypatch.setattr(code, 'github_json', api)
    result = code.find_examples('goal', lambda *a: None, lambda *a: None)
    assert [entry['repository'] for entry in result] == ['owner/one', 'owner/two']
    assert not calls
    monkeypatch.setattr(code, 'search_github_repositories', lambda *a, **k: {'items': [unknown, metadata()]})
    result = code.find_examples('goal', lambda *a: None, lambda *a: None)
    assert result[1]['repository'] == 'owner/unknown'
    assert calls == ['repos/owner/unknown/git/ref/heads/main', 'repos/owner/unknown/license']


def test_html_results_keep_their_turn_and_reuse_later_api_metadata(monkeypatch):
    monkeypatch.setattr(code, 'structured', lambda *a, **k: code.RepositoryQueries(queries=['one', 'two']))
    def search(query, per_page):
        if query.startswith('one'):
            return {'discovery': 'github_html_search', 'items': [{'full_name': 'a/html'}, {'full_name': 'c/both'}]}
        return {'items': [metadata('b/api'), metadata('c/both'), metadata('d/api')]}
    monkeypatch.setattr(code, 'search_github_repositories', search)
    seen = []
    def check(repo):
        seen.append(repo['full_name'])
        if repo['full_name'] == 'b/api':
            raise code.ExampleRejected('archived', '已归档')
        if repo['full_name'] == 'c/both':
            assert repo['license']['spdx_id'] == 'MIT'
        return repo
    monkeypatch.setattr(code, 'precheck_repository', check)
    monkeypatch.setattr(code, 'read_example', lambda repo, goal: {
        'repository': repo['full_name'], 'files': [{'text_sha256': repo['full_name']}]})
    code.find_examples('goal', lambda *a: None, lambda *a: None)
    assert seen == ['a/html', 'b/api', 'c/both']


def test_optional_readme_timeout_does_not_retry_or_block_case(monkeypatch):
    calls = []
    def download(url, **kwargs):
        calls.append(url)
        if url.endswith('README.md'):
            assert kwargs['read_timeout'] == 5
            raise code.Timeout()
        return url, BODY.encode(), 'text/plain'
    monkeypatch.setattr(code, 'download', download)
    monkeypatch.setattr(code, 'github_json', lambda path, params=None: {'object': {'sha': 'fixed'}}
                        if '/git/ref/' in path else {'tree': [dict(type='blob', path=p) for p in ['README.md', 'main.py']]})
    monkeypatch.setattr(code, 'structured', lambda prompt, context, schema, **k:
                        schema(paths=['main.py']) if schema is code.FileSelection else review())
    result = code.read_example(metadata(), '教学目标')
    assert result['review']['decision'] == 'accept'
    assert [url.split('/')[-1] for url in calls] == ['README.md', 'main.py']


def test_stalled_file_skips_candidate_after_trying_both_origins(monkeypatch):
    calls = []
    def download(url, **kwargs):
        calls.append(url)
        if '/owner/slow/' in url:
            raise code.Timeout()
        return url, (BODY + '# ' + url).encode(), 'text/plain'
    def respond(prompt, context, schema, **options):
        if schema is code.RepositoryQueries:
            return schema(queries=['one', 'two'])
        return schema(paths=['main.py']) if schema is code.FileSelection else review()
    monkeypatch.setattr(code, 'download', download)
    monkeypatch.setattr(code, 'structured', respond)
    monkeypatch.setattr(code, 'search_github_repositories', lambda *a, **k: {
        'items': [metadata('owner/' + name) for name in ['slow', 'first', 'second']]})
    monkeypatch.setattr(code, 'github_json', lambda path, params=None: {'object': {'sha': 'fixed'}}
                        if '/git/ref/' in path else {'tree': [dict(type='blob', path='main.py')]})
    saved = {}
    result = code.find_examples('goal', lambda *a: None, saved.__setitem__)
    assert [entry['repository'] for entry in result] == ['owner/first', 'owner/second']
    assert len(calls) == 4
    assert saved['code_examples']['rejected'][0]['category'] == 'source_unavailable'
    assert saved['case_evidence']['owner/slow']['manifest'][0]['path'] == 'main.py'


def test_budget_excludes_quota_wait_and_restricts_actual_model_attempts(monkeypatch):
    now=[0.0]
    monkeypatch.setattr(budgets.time,'monotonic',lambda:now[0])
    value=budgets.ResearchBudget(seconds=10,max_model_requests=2)
    with budgets.research_budget(value):
        with budgets.quota_wait():
            now[0]+=50
        assert value.remaining() == 10
        assert budgets.model_request_timeout() == 10
        assert budgets.model_request_timeout() == 10
        with pytest.raises(budgets.ResearchBudgetExceeded, match='模型请求'):
            budgets.model_request_timeout()
        now[0]+=11
        with pytest.raises(budgets.ResearchBudgetExceeded, match='活动时间'):
            value.remaining()
    assert budgets.current_budget() is None


def test_format_retries_consume_real_model_budget(monkeypatch):
    monkeypatch.setattr(model,'urlopen',lambda *a, **k:io.BytesIO(json.dumps({'choices':[{'message':{'content':'not json'}}]}).encode()))
    with model.model_context({'keys':{'deepseek':'test-key'}}):
        with budgets.research_budget(budgets.ResearchBudget(max_model_requests=2)) as value:
            with pytest.raises(budgets.ResearchBudgetExceeded):
                online.structured('test',{},code.FileSelection)
            assert value.model_requests == 2


def test_polling_removes_new_documentation_and_audit_bodies_without_mutation():
    job=dict(started_at=1,case_evidence={'a':{'files':[{'content':'private code'}]}},case_reviews={'a':['history']},
             code_examples={'accepted':[{'files':[{'content':'code','path':'main.py'}],
                                        'documentation':[{'path':'README.md','content':'long readme'}]}]})
    visible=public_job(job)
    assert 'case_evidence' not in visible and 'case_reviews' not in visible
    assert 'content' not in visible['code_examples']['accepted'][0]['documentation'][0]
    assert public_job(job,full=True)['case_evidence'] == job['case_evidence']
    assert job['code_examples']['accepted'][0]['documentation'][0]['content']=='long readme'
