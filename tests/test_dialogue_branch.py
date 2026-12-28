import json
from copy import deepcopy

import pytest

from app import main, dialogue_branch
from test_guided_learning import project, post_turn, tutor


@pytest.mark.parametrize('confidence,quote,route', [(0.95, '明天天气', 'branch'),
    (0.79, '明天天气', 'mainline'), (0.99, '不存在的原话', 'mainline'), (0.99, '', 'mainline')])
def test_branch_requires_confidence_and_student_quote(confidence, quote, route):
    def model(*args, **kwargs):
        yield json.dumps(dict(route='branch', confidence=confidence, quote=quote, reason='这个问题与当前图谱任务无关'))
    result = dialogue_branch.classify(model, '明天天气如何？', '分类模型', {}, {}, [])
    assert result['route'] == route


def test_copy_is_disposable_and_contains_full_history():
    history = [{'student': f'问题{i}', 'teacher': f'回复{i}'} for i in range(20)]
    baseline = deepcopy(history)
    def model(instruction, context, **kwargs):
        assert len(context['history']) == 20
        context['history'][0]['student'] = '局部修改'
        yield json.dumps({'content': '这是分支问题的一次性回答。'})
    text, status = dialogue_branch.answer(model, '问题', '目标', '主线', history, {})
    assert status == 'model' and '一次性' in text and history == baseline


def test_guided_branch_preserves_mainline_and_updates_only_portrait(project, monkeypatch):
    _, _, _, call, cid, sid, state, _ = project
    normal = tutor()
    seen = []
    def model(instruction, context, **kwargs):
        if '主线偏离判定器' in instruction:
            side = context['student'].startswith('换个话题')
            yield json.dumps(dict(route='branch' if side else 'mainline', confidence=0.99,
                quote='换个话题' if side else '', reason='偏离当前流程问题' if side else '属于当前阶段的概念解释'))
        elif '一次性分支答疑助手' in instruction:
            seen.append(deepcopy(context['history']))
            yield json.dumps({'content': '这是临时答疑，学习位置已经保留。'})
        else:
            yield from normal(instruction, context, **kwargs)
    monkeypatch.setattr(main, 'agent_model', lambda: model)
    state = post_turn(call, sid, state, '输入图像，输出类别，使用未参与训练的数据独立评价。', 'mainline-001')
    before = deepcopy(state)
    concept = before['sections'][0]['concept_ids'][0]
    question = '换个话题，我认为分类模型通过输入特征预测类别。能换个方向讨论吗？'
    monkeypatch.setattr(main, 'assess_dialogue', lambda *args: {'data': {'observations': [dict(
        concept_id=concept, score=81, quote=question, feedback='独立表述预测关系',
        next_step='继续验证', evidence_kind='explanation', citations=[])]}})
    state = post_turn(call, sid, state, question, 'branch-0001')
    assert state['turns'] == before['turns'] and state['evidence'] == before['evidence']
    for key in ('active_section', 'active_task_id', 'action', 'target_concepts', 'completed', 'introduced'):
        assert state.get(key) == before.get(key)
    assert state['ephemeral_branch']['profile_updated'] and not state['ephemeral_branch']['history_retained']
    assert seen == [[dict(student=turn['question'], teacher=turn['reply']['content']) for turn in before['turns']]]
    with main.db() as connection:
        uid = connection.execute('SELECT uid FROM items WHERE id=?', (sid,)).fetchone()['uid']
        records = main.items(connection, uid, 'branch_profile_evidence', cid)
        receipts = main.items(connection, uid, 'guided_branch_receipt', cid)
        assert len(records) == 1 and len(receipts) == 1
        assert 'question' not in receipts[0] and 'reply' not in receipts[0]
    repeated = post_turn(call, sid, state, question, 'branch-0001')
    assert repeated['version'] == state['version'] and repeated['turns'] == before['turns']
    assert 'ephemeral_branch' not in call('GET', f'/sessions/{sid}/learning-state')
    # Resume at the original main question; no side answer reaches teaching context.
    captured = []
    def resumed(instruction, context, **kwargs):
        if '项目式引导学习导师' in instruction:
            captured.extend(context['history'])
        yield from model(instruction, context, **kwargs)
    monkeypatch.setattr(main, 'agent_model', lambda: resumed)
    state = post_turn(call, sid, state, '我继续解释分类的输入和输出。', 'mainline-002')
    assert all(question not in json.dumps(row, ensure_ascii=False) for row in captured)
    assert len(state['turns']) == len(before['turns']) + 1


def test_ordinary_branch_is_never_saved_as_a_message(project):
    _, _, _, _, cid, sid, _, _ = project
    with main.db() as connection:
        uid = connection.execute('SELECT uid FROM items WHERE id=?', (sid,)).fetchone()['uid']
    result = main.persist(cid, sid, uid, dict(session_id=sid, question='分支问题',
        conversation_scope='branch', observations=[]), '临时分支回答')
    assert result['content'] == '临时分支回答' and 'id' not in result
    with main.db() as connection:
        assert not main.history(connection, uid, cid, sid)
