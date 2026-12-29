"""Regressions for subject-neutral instructions and task-scoped knowledge."""
import ast
import json
from pathlib import Path

import pytest

from app import agents, online_learning as online
from app.course_material import Knowledge
from app.knowledge_quality import refine_knowledge
from app.project_workflow import fallback_plan, needs_code_project
from app.prompt_policy import DOMAIN_NEUTRAL_POLICY, domain_neutral_instruction


FORBIDDEN = ('梯度', '学习率', '反向传播', '岭回归', '最小二乘', '交叉验证', '过拟合',
             '混淆矩阵', '交叉熵', 'SGD', 'zero_grad', 'requires_grad', 'grad_fn',
             'loss.backward', 'optimizer.step', 'PyTorch', 'FastAPI', 'scikit-learn', 'CNN', 'NCHW',
             '少样本', 'RGB', 'transforms', 'softmax', '原型网络', '主键')
APP = Path(__file__).resolve().parents[1] / 'app'
PROMPT_MODULES = ('agents', 'online_learning', 'project_path', 'guided_learning', 'pedagogy',
                  'project_workflow', 'code_research', 'graph_pipeline', 'dialogue_branch',
                  'studio_agents', 'section_practice', 'reinforcement', 'teaching_links', 'prompt_policy', 'graph_contract')


@pytest.mark.parametrize('module', PROMPT_MODULES)
def test_runtime_prompt_modules_do_not_embed_subject_examples(module):
    # Constants catch inherited additions as well as instructions passed directly to model calls.
    tree = ast.parse((APP / (module + '.py')).read_text(encoding='utf-8-sig'))
    bad = [(node.lineno, word) for node in ast.walk(tree) if isinstance(node, ast.Constant)
           and isinstance(node.value, str) for word in FORBIDDEN if word in node.value]
    assert not bad, (module, bad)


def test_policy_is_idempotent_and_contains_no_subject_facts():
    instruction = domain_neutral_instruction('按来源检查引用。')
    assert instruction.startswith(DOMAIN_NEUTRAL_POLICY)
    assert domain_neutral_instruction(instruction) == instruction
    assert not any(word in instruction for word in FORBIDDEN)


def test_student_concepts_stay_in_context_instead_of_instruction():
    captured = []
    answer = '我认为梯度下降应依据学习率沿负梯度方向更新。'
    def model(instruction, context, **kwargs):
        captured.append((instruction, context))
        yield json.dumps({'observations': []})
    agents.run_workflow('assessment', model=model, answer=answer, candidates=[{
        'id': 'optimizer', 'label': '梯度下降', 'summary': '依据学习率沿负梯度更新。', 'refs': []}])
    assert len(captured) == 2
    assert all(not any(word in instruction for word in FORBIDDEN) for instruction, _ in captured)
    assert all('梯度下降' in json.dumps(context, ensure_ascii=False) for _, context in captured)


@pytest.mark.parametrize('labels', [
    ['段落', '主题句', '论点', '论据', '衔接', '摘要'],
    ['音节', '重音', '语调', '节奏', '连读', '停顿'],
    ['集合', '映射', '函数', '定义域', '值域', '复合函数'],
])
def test_graph_generation_uses_current_concepts_only(monkeypatch, labels):
    sources = [dict(id=i, section=label, text=label + '是本节需要解释的一个独立概念，其定义和适用条件由正文确定。')
               for i, label in enumerate(labels, 1)]
    graph = online.OnlineKnowledge(concepts=[dict(id=f'c{i}', label=label, summary=sources[i-1]['text'], sources=[i])
        for i, label in enumerate(labels, 1)], relations=[dict(source='c1', target='c2', type='prerequisite',
        reason='理解后一个概念需要先理解前者的定义', sources=[1, 2]), dict(source='c2', target='c3',
        type='prerequisite', reason='后者的定义使用了前者', sources=[2, 3])])
    plan = online.ResearchPlan(title='当前课程', scope='目标范围', assumed_background='入门',
        essential_concepts=labels, search_queries=['query one', 'query two'],
        project_deliverables=['可检查成果'], checkpoints=['解释定义', '说明应用'])
    calls = []
    def structured(instruction, context, schema, **kwargs):
        calls.append((instruction, context))
        if schema is online.ConceptActivities:
            return schema(activities=[dict(concept_index=node['concept_index'], objective='解释当前概念',
                activity='依据原文举例说明当前概念', checkpoint='说明当前概念的适用条件') for node in context['concepts']])
        assert schema is online.OnlineKnowledge
        return graph.model_copy(deep=True)
    monkeypatch.setattr(online, 'structured', structured)
    material = online.generate_online_graph('学习这些概念', plan, 1, sources, [])
    assert {node['label'] for node in material['knowledge']['nodes']} == set(labels)
    for instruction, context in calls:
        assert not any(word in instruction for word in FORBIDDEN)
        assert 'canonical_terms_if_applicable' not in context
        assert not any(word in json.dumps(context, ensure_ascii=False) for word in FORBIDDEN)


def test_data_driven_ontology_does_not_add_its_topics_to_unrelated_graph():
    graph = Knowledge(concepts=[dict(id='p', label='段落', summary='段落是文章中的一个表达单元。', sources=[1])])
    result, quality = refine_knowledge(graph, [dict(id=1, text='段落是文章中的一个表达单元。')])
    assert [node.label for node in result.concepts] == ['段落']
    assert quality['gaps'] == [] and quality['definition_ledger'] == []


def test_fallback_uses_sections_and_cannot_invent_domain_pipeline():
    section = dict(id='current', title='处理文本', objective='完成段落重排并输出摘要', programming=True)
    run = dict(goal='编写文本整理程序', sections=[section])
    result = fallback_plan(run)
    assert len(result['tasks']) == 1 and result['tasks'][0]['objective'] == section['objective']
    assert not any(word in json.dumps(result, ensure_ascii=False) for word in FORBIDDEN)
    assert not needs_code_project(dict(goal='理解图像表达', sections=[{**section, 'programming': False}]))
