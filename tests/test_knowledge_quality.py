import pytest

from app.course_material import Knowledge, Design, build_knowledge, build_teaching_plan, course_material
from app.knowledge_quality import QUALITY_VERSION, VOCABULARY, refine_knowledge, vocabulary_key
from app.learning import graph
from app.guided_learning import make_sections
from app.agents import run_workflow


def concept(key, label, **values):
    return {"id": key, "label": label, "summary": label + "的原理", "sources": [1], **values}


def test_vocabulary_round_trips_and_does_not_merge_general_and_specialized_methods():
    assert all(vocabulary_key(label) == key for key, (label, _) in VOCABULARY.items())
    assert vocabulary_key("卷积层（Convolutional Layer）") == "convolution"
    assert vocabulary_key("梯度下降") != vocabulary_key("随机梯度下降")


def test_normalization_separates_tasks_merges_duplicates_and_recovers_foundations():
    sources = [{"id": 1, "text": "卷积神经网络 CNN 包含卷积层与池化层。损失函数衡量预测误差，梯度描述变化方向，反向传播计算梯度。计算图：记录运算及依赖。梯度下降更新参数。过拟合是训练与泛化的差异，Dropout 用于正则化。", "section": "原理"}]
    raw = Knowledge(concepts=[concept("cnn", "CNN"), concept("conv", "卷积层"),
        concept("definition", "卷积层定义"), concept("code", "编写模型代码", kind="implementation"),
        concept("accuracy", "测试准确率")], relations=[
        {"source": "accuracy", "target": "conv", "type": "prerequisite"},
        {"source": "conv", "target": "cnn", "type": "prerequisite"}])
    refined, quality = refine_knowledge(raw, sources)
    nodes, edges = build_knowledge(refined, 1, sources)
    labels = [node["label"] for node in nodes.values()]
    assert labels.count("卷积层") == 1 and "卷积层定义" not in labels
    assert "编写模型代码" not in labels
    assert {"损失函数", "梯度", "反向传播", "梯度下降", "过拟合", "Dropout"} <= set(labels)
    by_label = {node["label"]: node["id"] for node in nodes.values()}
    pairs = {(edge["from"], edge["to"]) for edge in edges if edge["type"] == "prerequisite"}
    assert (by_label["分类准确率"], by_label["卷积层"]) not in pairs
    assert (by_label["损失函数"], by_label["反向传播"]) in pairs
    assert (by_label["梯度"], by_label["反向传播"]) in pairs
    assert any(edge["from"] == by_label["卷积层"] and edge["to"] == by_label["卷积神经网络"] and edge["type"] == "part_of" for edge in edges)
    assert next(node for node in nodes.values() if node["label"] == "卷积神经网络")["kind"] == "overview"
    assert quality["status"] == "validated" and quality["corrections"]


def test_absent_foundation_is_reported_not_hallucinated():
    raw = Knowledge(concepts=[concept("bp", "反向传播")])
    output, report = refine_knowledge(raw, [{"id": 1, "text": "反向传播用于训练神经网络。"}])
    assert [node.label for node in output.concepts] == ["反向传播"]
    assert report["status"] == "needs_material"
    assert {gap["concept"] for gap in report["gaps"]} == {"梯度", "损失函数", "计算图"}


def test_api_names_and_workflow_steps_are_not_published_as_knowledge():
    labels = ["反向传播", "loss.backward()", "requires_grad属性", "optimizer.step()", "训练与测试循环", "优化循环", "测试循环", "Dropout实现", "梯度清零"]
    output, report = refine_knowledge(Knowledge(concepts=[concept(str(index), label) for index, label in enumerate(labels)]),
        [{"id": 1, "text": "反向传播计算梯度。"}])
    assert [node.label for node in output.concepts] == ["反向传播"]
    assert len(report["corrections"]) == 8


def test_unsubstantiated_unknown_dependencies_are_removed():
    output, report = refine_knowledge(Knowledge(concepts=[concept("a", "概念甲"), concept("b", "概念乙")],
        relations=[{"source": "a", "target": "b", "type": "prerequisite"}]), [{"id": 1, "text": "概念甲与概念乙。"}])
    assert output.relations == [] and report["corrections"]


def test_invalid_source_and_cycles_fail_closed():
    with pytest.raises(ValueError):
        refine_knowledge(Knowledge(concepts=[concept("bad", "伪造", sources=[99])]), [{"id": 1, "text": "正文"}])
    relations = [{"source": left, "target": right, "type": "prerequisite", "reason": "原理依赖", "sources": [1]}
                 for left, right in [("a", "b"), ("b", "a")]]
    refined, report = refine_knowledge(Knowledge(concepts=[concept("a", "概念甲"), concept("b", "概念乙")], relations=relations), [{"id": 1, "text": "正文"}])
    assert len(refined.relations) == 0
    assert any("环路" in correction for correction in report["corrections"])


def test_no_learning_score_is_inferred_from_concept_hierarchy():
    import time
    material = {"knowledge": {"nodes": [
        {"id": "a", "label": "损失函数", "sources": [], "aliases": []},
        {"id": "b", "label": "反向传播", "sources": [], "aliases": []}],
        "edges": [{"from": "a", "to": "b", "type": "prerequisite"}]}, "advice": {}}
    unknown = graph([], [], [], [], material)
    before, after = [node for node in unknown["nodes"] if node["type"] == "topic"]
    assert before["mastery"] is None and before["cognitive_state"] == "unassessed"
    assert after["readiness"] == "blocked" and after["prerequisite_gaps"] == ["a"]
    observations = [{"id": 1, "created": int(time.time()), "type": "资料问答", "observations": [
        {"concept_id": "a", "score": 90, "next_step": "验证新例子"}]}]
    assessed = graph([], observations, [], [], material)
    before, after = [node for node in assessed["nodes"] if node["type"] == "topic"]
    assert before["cognitive_state"] == "developing" and before["evidence_strength"] == "limited"
    assert after["readiness"] == "blocked" and after["mastery"] is None


def test_independent_branches_do_not_gain_fake_sequential_prerequisites():
    lesson = {"stage": "基础", "minutes": 5, "objective": "理解", "hook": "为什么", "activity": "解释原理", "checkpoint": "说明", "exit_ticket": "总结"}
    concepts = {key: {"id": key, "label": key, "sources": [{"document_id": 1, "chunk": 1}]} for key in ("a", "b", "c")}
    design = Design(lessons=[{**lesson, "title": key, "concepts": [key]} for key in concepts])
    material = build_teaching_plan(design, 1, concepts, [{"from": "a", "to": "c", "type": "prerequisite"}])
    sections = make_sections(material, [{"id": 1, "name": "课程", "chunks": [{"section": "基础", "snippet": "正文"}]}])
    assert sections[0]["prerequisites"] == [] and sections[1]["prerequisites"] == []
    assert sections[2]["prerequisites"] == [sections[0]["id"]]


def test_missing_material_blocks_cards_until_another_document_supplies_the_foundation():
    def document(identifier, labels, gaps):
        return {"id": identifier, "material": {"status": "ready", "knowledge": {
            "nodes": [{"id": label, "label": label, "aliases": [], "sources": []} for label in labels],
            "edges": [], "quality": {"version": 2, "gaps": gaps}}, "plan": {
            "nodes": [{"id": "lesson:" + str(identifier)}],
            "edges": [{"from": "lesson:" + str(identifier), "to": label, "type": "teaches"} for label in labels]}, "advice": []}}
    missing = [{"concept": "损失函数", "required_by": "反向传播"}]
    first = document(1, ["反向传播"], missing)
    blocked = course_material([first])
    assert blocked["knowledge"]["quality"]["status"] == "needs_material"
    assert not blocked["plan"]["nodes"]
    resolved = course_material([first, document(2, ["损失函数"], [])])
    assert not resolved["knowledge"]["quality"]["gaps"]
    assert len(resolved["plan"]["nodes"]) == 2


def test_failed_independent_review_never_publishes_lesson_cards():
    import json
    calls = []
    def model(instruction, context, **options):
        calls.append(instruction)
        if len(calls) == 1:
            yield json.dumps({"concepts": [concept("a", "概念甲")]})
    result = run_workflow("material", model=model, course="基础", document_id=1,
        sources=[{"id": 1, "section": "基础", "text": "概念甲的定义与具体例子。"}], learner_evidence={})
    assert len(calls) == 2
    assert "material" not in result["data"]
    assert "审查" in result["trace"][-1]["reason"]


def test_plan_conflict_is_not_hidden_by_dropping_dependencies():
    lesson = {"stage": "基础", "minutes": 5, "objective": "理解", "hook": "为什么", "activity": "解释原理", "checkpoint": "说明", "exit_ticket": "总结"}
    concepts = {key: {"id": key, "label": key} for key in ("a", "b", "c", "d")}
    design = Design(lessons=[{**lesson, "title": "混合一", "concepts": ["a", "d"]},
                             {**lesson, "title": "混合二", "concepts": ["b", "c"]}])
    with pytest.raises(ValueError, match="循环"):
        build_teaching_plan(design, 1, concepts, [
            {"from": "a", "to": "b", "type": "prerequisite"},
            {"from": "c", "to": "d", "type": "prerequisite"}])


def test_missing_lesson_gets_a_source_grounded_diagnostic_not_a_dropped_concept():
    lesson = {"stage": "基础", "minutes": 5, "objective": "理解", "hook": "为什么", "activity": "解释原理", "checkpoint": "说明", "exit_ticket": "总结"}
    concepts = {key: {"id": key, "label": key} for key in ("a", "b")}
    output = Design(lessons=[{**lesson, "title": "基础", "concepts": ["a"]}])
    material = build_teaching_plan(output, 1, concepts, [{"from": "a", "to": "b", "type": "prerequisite"}], complete=True)
    assert len(material["plan"]["nodes"]) == 2
    assert material["plan"]["nodes"][-1]["origin"] == "source_grounded_supplement"
    assert {edge["to"] for edge in material["plan"]["edges"] if edge["type"] == "teaches"} == {"a", "b"}


def versioned_document(identifier, version):
    concept_id = 'concept:' + str(identifier)
    lesson_id = 'lesson:' + str(identifier)
    report = {'version': version, 'status': 'validated'} if version is not None else {}
    return {'id': identifier, 'name': '课程资料' + str(identifier), 'material': {'status': 'ready',
        'knowledge': {'nodes': [{'id': concept_id, 'label': '知识点' + str(identifier), 'aliases': [],
            'summary': '知识定义', 'sources': [{'document_id': identifier, 'chunk': 1}]}], 'edges': [], 'quality': report},
        'plan': {'nodes': [{'id': lesson_id}], 'edges': [{'from': lesson_id, 'to': concept_id, 'type': 'teaches'}]},
        'advice': []}}


@pytest.mark.parametrize('versions, expected', [([QUALITY_VERSION], 'validated'),
    ([QUALITY_VERSION - 1], 'legacy'), ([None], 'legacy'),
    ([QUALITY_VERSION - 1, QUALITY_VERSION], 'mixed_versions'),
    ([QUALITY_VERSION, QUALITY_VERSION - 1], 'mixed_versions')])
def test_graph_quality_versions_are_scoped_to_source_documents(versions, expected):
    from copy import deepcopy
    documents = [versioned_document(index, version) for index, version in enumerate(versions, 1)]
    original = deepcopy(documents)
    result = course_material(documents)
    quality = result['knowledge']['quality']
    assert quality['status'] == expected
    assert len(result['knowledge']['nodes']) == len(documents)
    assert len(result['plan']['nodes']) == len(documents)
    assert [report['name'] for report in quality['documents']] == [document['name'] for document in documents]
    assert documents == original
    if expected == 'mixed_versions':
        old_name = next(document['name'] for document in documents
            if document['material']['knowledge']['quality']['version'] < QUALITY_VERSION)
        assert any(old_name in correction and '不表示新图谱生成失败' in correction for correction in quality['corrections'])


@pytest.mark.parametrize('failure, expected', [('gaps', 'needs_material'), ('unresolved_issues', 'needs_review')])
def test_mixed_version_reporting_does_not_hide_quality_failures(failure, expected):
    documents = [versioned_document(1, QUALITY_VERSION - 1), versioned_document(2, QUALITY_VERSION)]
    documents[1]['material']['knowledge']['quality'][failure] = ([{'concept': '缺失概念', 'required_by': '目标知识'}]
        if failure == 'gaps' else [{'type': 'invalid_relation'}])
    result = course_material(documents)
    assert result['knowledge']['quality']['status'] == expected
    assert result['plan']['nodes'] == []
