import json
import pytest
from fastapi.testclient import TestClient

from app import main
from app.guided_learning import progress, predict_project, validate_path


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "project.sqlite3")
    for name in ("LEARNING_MYSQL_URL", "DEEPSEEK_API_KEY", "LEARNING_RETRIEVAL", "LEARNING_DEBUG_UNLOCK"):
        monkeypatch.delenv(name, raising=False)
    with TestClient(main.app) as client:
        def register(name):
            response = client.post('/api/auth/register', json={'username': name, 'password': 'test-password'})
            return {'Authorization': 'Bearer ' + response.json()['data']['token']}
        headers = register('project-student')
        other = register('other-student')
        def call(method, path, **kwargs):
            response = client.request(method, '/api' + path, headers=headers, **kwargs)
            assert response.status_code == 200, response.text
            return response.json()['data']
        cid = call('POST', '/courses', json={'content': 'CNN'})['id']
        with main.db() as c:
            uid = c.execute("SELECT id FROM users WHERE name=?", ('project-student',)).fetchone()['id']
            did = main.put(c, uid, 'document', {'name': 'cnn.md', 'sha': 'original', 'chunks': [
                {'section': '分类', 'snippet': '分类模型根据输入特征预测类别，测试集用于独立评价模型。'},
                {'section': '卷积', 'snippet': '卷积使用局部窗口提取图像特征。'}]}, cid)
            document, _ = main.get(c, uid, 'document', did, cid)
            document['material'] = {'status': 'ready', 'knowledge': {'nodes': [
                {'id': 'concept:classification', 'label': '分类', 'aliases': [], 'summary': '预测样本类别',
                 'sources': [{'document_id': did, 'chunk': 1}]},
                {'id': 'concept:convolution', 'label': '卷积', 'aliases': [], 'summary': '提取局部图像特征',
                 'sources': [{'document_id': did, 'chunk': 2}]}],
                'edges': [{'from': 'concept:classification', 'to': 'concept:convolution', 'type': 'prerequisite'}]},
                'plan': {'nodes': [
                    {'id': 'lesson:1', 'title': '分类任务', 'objective': '理解分类任务', 'activity': '说明输入与类别', 'checkpoint': '说明评价方式'},
                    {'id': 'lesson:2', 'title': '卷积层', 'objective': '编写卷积模型', 'activity': '实现模型', 'checkpoint': '说明维度'}],
                    'edges': [{'from': 'lesson:1', 'to': 'concept:classification', 'type': 'teaches'},
                              {'from': 'lesson:2', 'to': 'concept:convolution', 'type': 'teaches'}]}, 'advice': []}
            main.update_body(c, uid, did, document)
        def create(goal='建立分类模型'):
            sid = call('POST', '/guided/sessions', json={'course_id': cid, 'content': goal, 'goal': goal})['id']
            state = call('POST', f'/sessions/{sid}/guided/initialize')
            return sid, state
        sid, state = create()
        yield client, headers, other, call, cid, sid, state, create


def tutor(score=90, action='verify'):
    def model(instruction, context, **kwargs):
        if '证据评估器' in instruction:
            if context['student'].startswith('你好'):
                yield json.dumps({'evidence': []})
                return
            concept = context['section']['concept_ids'][0]
            ev = [{'concept_id': concept, 'dimension': d, 'source': 'dialogue',
                   'quote': context['student'], 'score': score, 'reason': '能够解释输入、目标及验证依据。'}
                  for d in context['section']['weights'] if d != 'implementation']
            if context['files'] and 'implementation' in context['section']['weights']:
                path, code = next(iter(context['files'].items()))
                ev.append({'concept_id': concept, 'dimension': 'implementation', 'source': 'code',
                           'file': path, 'quote': code, 'score': score, 'reason': '实现任务要求。'})
            yield json.dumps({'evidence': ev})
        elif '项目式引导学习导师' in instruction:
            yield json.dumps({'action': action, 'content': '如果评价数据与训练数据重合，会发生什么？请解释。',
                              'target_concepts': context['section']['concept_ids'], 'file': '', 'line': 1, 'citations': [1]})
        elif '静态推演器' in instruction:
            yield json.dumps({'status': 'output', 'result': '3', 'explanation': '跨文件调用求和。',
                              'assumptions': '输入参数按代码给定。', 'file': 'main.py', 'line': 2})
    return model


def post_turn(call, sid, state, content, key):
    return call('POST', f'/sessions/{sid}/guided/messages', json={'request_id': key, 'content': content,
                'version': state['version'], 'workspace_version': state['workspace_version']})


def test_evidence_unlock_downward_scores_and_idempotency(project, monkeypatch):
    _, _, _, call, cid, sid, state, _ = project
    assert state['status'] == 'ready' and state['sections'][1]['status'] == 'locked'
    assert '输入是什么' in state['opening'] and state['sections'][0]['score'] == 0
    monkeypatch.setattr(main, 'agent_model', lambda: tutor())
    state = post_turn(call, sid, state, '输入图像，输出类别，需要独立数据来评价分类模型。', 'answer-0001')
    assert len(state['evidence']) == 3
    assert state['sections'][0]['score'] == 90 and state['sections'][1]['status'] == 'locked'
    same = post_turn(call, sid, state, '输入图像，输出类别，需要独立数据来评价分类模型。', 'answer-0001')
    assert same['version'] == state['version'] and len(same['evidence']) == 3
    repeated = post_turn(call, sid, state, '输入图像，输出类别，需要独立数据来评价分类模型。', 'answer-0002')
    assert len(repeated['evidence']) == 3 and repeated['sections'][1]['status'] == 'locked'
    state = post_turn(call, sid, repeated, '评价集不能参与参数更新，否则不能反映新数据的泛化能力。', 'answer-0003')
    assert state['sections'][0]['status'] == 'done' and state['sections'][1]['status'] == 'current'
    assert len(state['completed']) == 1
    unchanged = post_turn(call, sid, state, '你好，想请你解释一下这里。', 'answer-0004')
    assert unchanged['sections'][0]['score'] == 90
    monkeypatch.setattr(main, 'agent_model', lambda: tutor(score=10))
    lowered = post_turn(call, sid, unchanged, '我认为用训练集测试就能证明模型的泛化能力。', 'answer-0005')
    assert lowered['sections'][0]['score'] < 90
    assert lowered['sections'][0]['needs_review']
    assert lowered['sections'][0]['status'] == 'done' and lowered['sections'][1]['status'] == 'current'
    profile = call('GET', f'/graphs/profile/{cid}')
    assert next(n for n in profile['nodes'] if n.get('concept_id') == 'concept:classification')['mastery'] < 90


def test_delete_section_history_preserves_evidence_progress_files_and_other_projects(project, monkeypatch):
    client, headers, other, call, cid, sid, state, create = project
    monkeypatch.setattr(main, 'agent_model', lambda: tutor())
    state = post_turn(call, sid, state, '输入图像，独立评价分类模型。', 'delete-answer-1')
    state = post_turn(call, sid, state, '训练集不能替代测试集评价泛化能力。', 'delete-answer-2')
    state = call('POST', f'/sessions/{sid}/files', json={'path': 'model.py', 'content': 'print(1)'})
    other_sid, other_state = create('另一个项目')
    other_state = post_turn(call, other_sid, other_state, '分类根据特征预测标签。', 'other-answer-1')
    endpoint = f'/sessions/{sid}/sections/lesson:1/messages'
    for auth, path, version, expected in [(other, endpoint, state['version'], 404),
            (headers, endpoint, state['version'] - 1, 409),
            (headers, f'/sessions/{sid}/sections/missing/messages', state['version'], 404)]:
        response = client.request('DELETE', '/api' + path, headers=auth, json={'version': version})
        assert response.status_code == expected
    assert call('GET', f'/sessions/{sid}/learning-state')['turns'] == state['turns']
    graph = call('GET', f'/graphs/profile/{cid}')
    deleted = call('DELETE', endpoint, json={'version': state['version']})
    assert deleted['turns'] == [] and deleted['version'] == state['version'] + 1
    for key in ('evidence', 'completed', 'sections', 'files', 'workspace_version', 'active_section'):
        assert deleted[key] == state[key]
    assert call('GET', f'/graphs/profile/{cid}') == graph
    assert call('GET', f'/sessions/{other_sid}/learning-state')['turns'] == other_state['turns']
    assert call('GET', f'/sessions/{sid}/learning-state')['turns'] == []
    assert call('DELETE', endpoint, json={'version': deleted['version']})['version'] == deleted['version']


def test_delete_section_history_rejects_inflight_tutoring(project):
    import time
    client, headers, _, call, cid, sid, state, _ = project
    with main.db() as connection:
        uid = connection.execute('SELECT id FROM users WHERE name=?', ('project-student',)).fetchone()['id']
        run = next(item for item in main.items(connection, uid, 'learning_run', cid) if item['session_id'] == sid)
        run['pending'] = {'request_id': 'inflight-request', 'started': time.time()}
        main.update_body(connection, uid, run['id'], run)
    response = client.request('DELETE', f'/api/sessions/{sid}/sections/lesson:1/messages',
                              headers=headers, json={'version': state['version']})
    assert response.status_code == 409
    assert call('GET', f'/sessions/{sid}/learning-state')['version'] == state['version']


def test_workspace_isolation_versions_snapshots_and_simulation(project, monkeypatch):
    client, headers, other, call, _, sid, state, create = project
    base = f'/sessions/{sid}'
    state = call('POST', base + '/files', json={'path': 'main.py', 'content': 'from helper import add\nprint(add(1, 2))'})
    fid = state['files'][0]['id']
    state = call('POST', base + '/files', json={'path': 'helper.py', 'content': 'def add(a, b):\n    return a + b'})
    assert call('GET', base + '/learning-state')['files'] == state['files']
    assert client.get('/api' + base + '/files', headers=other).status_code == 404
    sid2, second = create('独立项目')
    assert second['files'] == []
    assert client.put(f'/api/sessions/{sid2}/files/{fid}', headers=headers,
                      json={'path': 'main.py', 'content': '', 'revision': 1}).status_code == 404
    for bad in ['../escape.py', '/abs.py', 'D:/escape.py', 'test.txt', 'utils/../x.py', 'a\\b.py']:
        assert client.post('/api' + base + '/files', headers=headers, json={'path': bad}).status_code == 422
    assert client.post('/api' + base + '/files', headers=headers, json={'path': 'MAIN.py'}).status_code == 409
    state = call('PUT', base + f'/files/{fid}', json={'path': 'main.py', 'content': 'from helper import add\nprint(add(1, 2))\n', 'revision': 1})
    assert client.put('/api' + base + f'/files/{fid}', headers=headers,
                      json={'path': 'main.py', 'content': 'overwrite', 'revision': 1}).status_code == 409
    seen = []
    def model(instruction, context, **kwargs):
        seen.append(context)
        yield from tutor()(instruction, context, **kwargs)
    monkeypatch.setattr(main, 'agent_model', lambda: model)
    payload = {'request_id': 'simulate-001', 'entry': 'main.py', 'workspace_version': state['workspace_version']}
    simulation = call('POST', base + '/simulations', json=payload)
    assert set(seen[0]['files']) == {'main.py', 'helper.py'}
    assert simulation['prediction']['status'] == 'output'
    assert call('POST', base + '/simulations', json=payload)['id'] == simulation['id']
    assert call('GET', base + '/learning-state')['evidence'] == []
    state = call('PUT', base + f'/files/{fid}', json={'path': 'main.py', 'content': 'print(4)', 'revision': 2})
    assert state['simulations'][0]['workspace_version'] < state['workspace_version']
    assert client.post('/api' + base + '/guided/messages', headers=headers, json={
        'request_id': 'answer-stale', 'content': '这个结果代表什么？', 'version': state['version'],
        'workspace_version': state['workspace_version'], 'simulation_id': simulation['id']}).status_code == 409
    with main.db() as c:
        uid = c.execute("SELECT id FROM users WHERE name=?", ('project-student',)).fetchone()['id']
        snapshot, _ = main.get(c, uid, 'project_snapshot', simulation['snapshot_id'])
        assert snapshot['files']['main.py'] != 'print(4)'
    state = call('DELETE', base + f'/files/{fid}', json={'revision': 3})
    assert len(state['files']) == 1


def test_offline_retry_does_not_score_and_lost_response_recovers(project, monkeypatch):
    client, headers, _, call, _, sid, state, _ = project
    text = '输入图像，预测类别，独立测试集用于评价泛化能力。'
    pending = post_turn(call, sid, state, text, 'retry-answer')
    assert pending['evidence'] == [] and pending['turns'][0]['status'] == 'pending'
    monkeypatch.setattr(main, 'agent_model', lambda: tutor())
    done = post_turn(call, sid, pending, text, 'retry-answer')
    assert done['turns'][0]['status'] == 'done' and len(done['turns']) == 1
    replay = post_turn(call, sid, pending, text, 'retry-answer')
    assert replay['version'] == done['version'] and len(replay['evidence']) == len(done['evidence'])
    assert client.post(f'/api/sessions/{sid}/guided/messages', headers=headers, json={
        'request_id': 'retry-answer', 'content': '换成另一个回答', 'version': done['version'],
        'workspace_version': done['workspace_version']}).status_code == 409


def test_programming_gate_requires_code_and_explanation(project, monkeypatch):
    client, headers, _, call, _, sid, state, _ = project
    monkeypatch.setattr(main, 'agent_model', lambda: tutor())
    state = post_turn(call, sid, state, '分类预测类别，使用独立数据评价。', 'gate-answer1')
    state = post_turn(call, sid, state, '训练数据不能代表新数据，不能替代独立评价。', 'gate-answer2')
    state = call('POST', f'/sessions/{sid}/sections/activate', json={'section_id': 'lesson:2', 'version': state['version']})
    state = post_turn(call, sid, state, '卷积提取局部特征，共享参数减少需要学习的权重数量。', 'gate-answer3')
    assert state['sections'][1]['score'] < 75 and state['sections'][1]['status'] != 'done'
    state = call('POST', f'/sessions/{sid}/files', json={'path': 'model.py', 'content': 'def forward(image):\n    return image'})
    state = post_turn(call, sid, state, '窗口沿空间维度滑动，对每个区域使用同一组参数提取特征。', 'gate-answer4')
    assert state['sections'][1]['status'] == 'current'
    assert not state['sections'][1]['requirements']['project_tasks']
    assert not state['project_status']['code_complete']


def test_incomplete_or_fabricated_assessment_cannot_unlock(project, monkeypatch):
    _, _, _, call, _, sid, state, _ = project
    def dishonest(instruction, context, **kwargs):
        if '证据评估器' in instruction:
            yield json.dumps({'evidence': [{'concept_id': 'concept:classification', 'dimension': 'concept',
                'source': 'dialogue', 'quote': '并不存在的学生表达', 'score': 100, 'reason': '很好'}]})
        else:
            yield from tutor()(instruction, context, **kwargs)
    monkeypatch.setattr(main, 'agent_model', lambda: dishonest)
    state = post_turn(call, sid, state, '你能帮我解释一下吗？', 'fabricate-01')
    assert state['evidence'] == [] and state['sections'][1]['status'] == 'locked'
    monkeypatch.setattr(main, 'agent_model', lambda: lambda *args, **kwargs: iter(['invalid json']))
    state = post_turn(call, sid, state, '输入是图像，输出为类别，需要验证预测能力。', 'invalid-json')
    assert state['evidence'] == [] and state['turns'][-1]['status'] == 'pending'


def test_related_prior_is_traceable_but_not_unlocking_and_other_users_excluded(project, monkeypatch):
    _, _, _, call, _, sid, state, create = project
    monkeypatch.setattr(main, 'agent_model', lambda: tutor())
    state = post_turn(call, sid, state, '分类任务将输入映射为类别，测试集用于评价。', 'prior-answer')
    new_sid, new = create('另一个分类项目')
    assert new['priors'] and new['priors'][0]['source_session_id'] == sid
    assert new['priors'][0]['source_event_id']
    assert new['evidence'] == [] and new['sections'][0]['score'] == 0
    assert new['sections'][1]['status'] == 'locked'


def test_missing_graph_is_retryable(project):
    client, headers, _, call, cid, _, _, _ = project
    with main.db() as c:
        uid = c.execute("SELECT id FROM users WHERE name=?", ('project-student',)).fetchone()['id']
        doc = main.items(c, uid, 'document', cid)[0]
        doc['material'] = {'status': 'unavailable'}
        main.update_body(c, uid, doc['id'], doc)
    sid = call('POST', '/guided/sessions', json={'course_id': cid, 'content': '待生成', 'goal': '学习分类'})['id']
    state = call('POST', f'/sessions/{sid}/guided/initialize')
    assert state['status'] == 'pending' and not state['sections']
    assert client.post(f'/api/sessions/{sid}/guided/messages', headers=headers, json={
        'request_id': 'not-ready-001', 'content': '开始学习', 'version': state['version'],
        'workspace_version': 0}).status_code == 409


def test_unknown_abilities_cannot_be_renormalized_and_training_is_uncertain():
    section = {'id': 'lesson', 'title': '概念', 'objective': '解释概念', 'concept_ids': ['c'],
        'programming': False, 'weights': {'concept': .4, 'reasoning': .35, 'application': .25}, 'prerequisites': []}
    rows = [{'section_id': 'lesson', 'concept_id': 'c', 'dimension': 'concept', 'score': 100,
             'weight': 2, 'verification': True, 'source': 'dialogue', 'event_id': 1}]
    result = progress([section], rows, {})[0]
    assert result['score'] == 40 and not result['eligible'] and result['coverage'] == 33
    predicted = predict_project(tutor(), {'main.py': 'import torch\nprint(torch.rand(1))'}, 'main.py', '')
    assert predicted['status'] == 'uncertain'
    syntax = predict_project(None, {'main.py': 'def broken('}, 'main.py', '')
    assert syntax['status'] == 'error'
    assert validate_path('utils/data.py') == 'utils/data.py'
    missing = predict_project(None, {'main.py': 'from local_data import load'}, 'main.py', '')
    assert missing['status'] == 'uncertain' and 'local_data' in missing['result']


def test_file_changed_during_model_call_cannot_commit_stale_scores(project, monkeypatch):
    client, headers, _, call, _, sid, state, _ = project
    state = call('POST', f'/sessions/{sid}/files', json={'path': 'main.py', 'content': 'print(1)'})
    fid = state['files'][0]['id']
    changed = False
    def model(instruction, context, **kwargs):
        nonlocal changed
        if '证据评估器' in instruction and not changed:
            changed = True
            call('PUT', f'/sessions/{sid}/files/{fid}', json={'path': 'main.py', 'content': 'print(2)', 'revision': 1})
        yield from tutor()(instruction, context, **kwargs)
    monkeypatch.setattr(main, 'agent_model', lambda: model)
    response = client.post(f'/api/sessions/{sid}/guided/messages', headers=headers, json={
        'request_id': 'concurrent-edit', 'content': '输入是图像，输出是类别，需要独立评价。',
        'version': state['version'], 'workspace_version': state['workspace_version']})
    assert response.status_code == 409
    recovered = call('GET', f'/sessions/{sid}/learning-state')
    assert recovered['evidence'] == [] and recovered['files'][0]['content'] == 'print(2)'
    assert recovered['turns'][0]['status'] == 'pending' and recovered['pending'] is None
