import json

import pytest
from fastapi.testclient import TestClient

from app import main, online_api, online_learning as online, web_sources
from app.course_material import Knowledge, Design, build_knowledge, build_teaching_plan
from app.knowledge_quality import grounded_definition
from app.knowledge_quality import DEPENDENCIES, FOUNDATIONS


def test_definition_preserves_causal_clause_after_chinese_comma():
    text = "过拟合（高方差）：相对于数据集规模，模型过度复杂，训练误差小而验证误差增大。"
    definition = grounded_definition(text, ["过拟合"])
    assert "训练误差小而验证误差增大" in definition


def test_gradient_descent_does_not_require_backpropagation_as_a_concept():
    assert ("gradient", "optimizer") in DEPENDENCIES
    assert ("backprop", "optimizer") not in DEPENDENCIES
    assert "backprop" not in FOUNDATIONS["optimizer"]


def test_statistical_rules_distinguish_practice_conditions_from_cognitive_dependencies():
    output = Knowledge(concepts=[{"id": str(index), "label": label, "summary": label + "的定义", "sources": [1]}
        for index, label in enumerate(["岭回归", "最小二乘", "交叉验证", "过拟合", "特征标准化"])],
        relations=[{"source": source, "target": target, "type": "prerequisite", "reason": "使用关联", "sources": [1]}
                   for source, target in [("0", "1"), ("2", "3"), ("4", "0")]])
    fixed, corrections = online.refine_statistical_dependencies(output)
    assert (fixed.relations[0].source, fixed.relations[0].target) == ("1", "0")
    assert all(edge.type == "related" for edge in fixed.relations[1:])
    assert len(corrections) == 3 and output.relations[0].source == "0"


@pytest.mark.parametrize("label", ["课程概览", "项目交付检查点", "梯度与自动求导", "梯度下降与参数更新"])
def test_online_schema_rejects_activity_and_combined_concepts(label):
    with pytest.raises(ValueError):
        online.OnlineKnowledge(concepts=[{"id": "x", "label": label, "summary": "可阅读的说明", "sources": [1]}])


def test_patch_preserves_correct_nodes_and_removes_only_requested_edges():
    original = Knowledge(concepts=[{"id": name, "label": name, "summary": name + "的定义", "sources": [1]} for name in ("特征", "标签", "分类")],
        relations=[{"source": "特征", "target": "分类", "type": "related", "sources": [1]},
                   {"source": "标签", "target": "分类", "type": "part_of", "sources": [1]},
                   {"source": "特征", "target": "分类", "type": "prerequisite", "sources": [1]},
                   {"source": "标签", "target": "分类", "type": "prerequisite", "sources": [1]}])
    patch = online.GraphPatch(remove_relations=[{"source": "标签", "target": "分类", "type": "part_of"}],
        update_concepts=[{"id": "标签", "label": "标签", "summary": "样本的目标类别", "sources": [1]}])
    fixed = online.apply_graph_patch(original, patch)
    assert fixed.concepts[0] == original.concepts[0]
    assert fixed.concepts[1].summary == "样本的目标类别"
    assert len(fixed.relations) == 3 and len(original.relations) == 4
    assert original.concepts[1].summary == "标签的定义"


def test_structured_retries_transport_failure_without_fabricating_response(monkeypatch):
    calls = []
    def complete(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionResetError("transient")
        yield json.dumps({"title": "入门项目", "scope": "概念基础", "assumed_background": "Python",
            "essential_concepts": [str(index) for index in range(6)], "search_queries": ["tutorial", "course"],
            "project_deliverables": ["程序"], "checkpoints": ["解释", "应用"]})
    monkeypatch.setattr(online, "completion", complete)
    assert online.structured("规划", {}, online.ResearchPlan).title == "入门项目"
    assert len(calls) == 2


def test_structured_retries_truncation_with_actionable_feedback(monkeypatch):
    calls = []
    def complete(instruction, context, **kwargs):
        calls.append(context)
        if len(calls) == 1:
            raise online.ModelOutputTruncated('模型输出达到长度上限，响应被截断')
        yield json.dumps(dict(title='文本整理', scope='独立结果检查', assumed_background='入门',
            essential_concepts=[str(i) for i in range(6)], search_queries=['query one', 'query two'],
            project_deliverables=['可检查结果'], checkpoints=['解释输入', '检查输出']))
    monkeypatch.setattr(online, 'completion', complete)
    result = online.structured('规划', {}, online.ResearchScope, max_attempts=2)
    assert result.title == '文本整理' and len(calls) == 2
    assert '被截断' in calls[1]['format_errors'][0]
    assert '不复述输入资料' in calls[1]['format_errors'][0]


def lesson_material(document_id=1):
    sources = [{"id": index, "section": "理论", "text": f"概念{index}的可验证定义以及示例。"} for index in range(1, 7)]
    output = Knowledge(concepts=[{"id": f"c{index}", "label": f"概念{index}", "summary": f"概念{index}的可验证定义", "sources": [index]} for index in range(1, 7)],
        relations=[{"source": "c1", "target": "c2", "type": "prerequisite", "reason": "理解概念2需要概念1的定义", "sources": [1, 2]},
                   {"source": "c2", "target": "c3", "type": "prerequisite", "reason": "理解概念3需要概念2的定义", "sources": [2, 3]}])
    concepts, edges = build_knowledge(output, document_id, sources)
    design = Design(lessons=[{"title": f"概念{index}", "stage": "入门", "minutes": 10, "concepts": [f"c{index}"],
        "objective": "解释定义", "hook": "你如何理解？", "activity": "对照原文分析示例", "checkpoint": "请解释机制",
        "exit_ticket": "总结区别"} for index in range(1, 7)])
    material = build_teaching_plan(design, document_id, concepts, edges)
    material["knowledge"]["quality"] = {"status": "validated", "version": 6}
    chunks = [{"section": source["section"], "snippet": source["text"], "url": "https://docs.python.org/3/tutorial/",
               "source_sha256": "a" * 64} for source in sources]
    return material, chunks


def test_structural_gate_does_not_infer_mastery_and_resolves_provenance():
    material, chunks = lesson_material()
    result = online.structural_review(material, chunks, 1)
    assert result["passed"] and result["score"] == 30
    material["knowledge"]["edges"][0]["sources"][0]["chunk"] = 300
    result = online.structural_review(material, chunks, 1)
    assert not result["passed"] and not result["checks"]["source_ids_resolve"]


def test_graph_cannot_pass_by_replacing_all_prerequisites_with_related():
    material, chunks = lesson_material()
    for edge in material["knowledge"]["edges"]:
        edge["type"] = "related"
    result = online.structural_review(material, chunks, 1)
    assert not result["passed"]
    assert result["checks"]["explicit_prerequisite_dependencies"] is False


@pytest.mark.parametrize("points,issues,expected", [(20, [], True), (15, [], True), (14.9, [], False), (20, ["错误先修边"], False)])
def test_strict_score_threshold_and_critical_issue_gate(monkeypatch, points, issues, expected):
    material, chunks = lesson_material()
    evidence = dict(target=material["knowledge"]["nodes"][0]["id"], chunk=1,
                    quote=chunks[0]["snippet"], finding="该原文提供了概念定义，可核查该节点的表述")
    dimensions = [online.Dimension(name=name, points=points if name == "goal_coverage" else maximum,
                                  reason="逐项核验", evidence=[evidence]) for name, maximum in online.RUBRIC.items()]
    monkeypatch.setattr(online, "structured", lambda *args, **kwargs: online.SemanticReview(dimensions=dimensions, critical_issues=issues,
        missing_concepts=[], incorrect_relations=[], repair_instructions=[]))
    plan = online.ResearchPlan(title="项目", scope="入门", assumed_background="Python基础", essential_concepts=[str(index) for index in range(6)],
        search_queries=["python tutorial", "python concepts"], project_deliverables=["程序"], checkpoints=["解释", "应用"])
    result = online.evaluate_graph("学习项目", plan, material, chunks, 1)
    assert result["passed"] is expected
    assert result["score"] == 80 + points


def test_invalid_quote_retries_with_feedback_and_retains_rejected_review(monkeypatch):
    material, chunks = lesson_material()
    evidence = dict(target=material['knowledge']['nodes'][0]['id'], chunk=1,
                    quote='这不是原文中的连续引文', finding='用于检查评分证据')
    review = online.SemanticReview(dimensions=[dict(name=key, points=maximum, reason='依据原文检查',
        evidence=[evidence]) for key, maximum in online.RUBRIC.items()],
        critical_issues=[], missing_concepts=[], incorrect_relations=[], repair_instructions=[])
    calls = []
    def score(instruction, context, schema, **kwargs):
        calls.append(context)
        result = review.model_copy(deep=True)
        if len(calls) > 1:
            assert context['evidence_validation_errors'] and context['invalid_review']
            for dimension in result.dimensions:
                dimension.evidence[0].quote = chunks[0]['snippet']
        return result
    monkeypatch.setattr(online, 'structured', score)
    plan = online.ResearchPlan(title='基础', scope='基础概念', assumed_background='入门',
        essential_concepts=[str(i) for i in range(6)], search_queries=['a', 'b'],
        project_deliverables=['解释'], checkpoints=['解释', '应用'])
    result = online.evaluate_graph('基础目标', plan, material, chunks, 1)
    assert len(calls) == 2 and result['passed']
    assert result['evidence_retries'][0]['rejected_review']['dimensions'][0]['evidence'][0]['quote'] == evidence['quote']
    assert result['semantic']['dimensions'][0]['evidence'][0]['quote'] == chunks[0]['snippet']


def test_numbered_evidence_resolves_real_chunk_and_quote_after_bad_selection(monkeypatch):
    material, chunks = lesson_material()
    target = material['knowledge']['nodes'][0]['id']
    calls = []
    def select(instruction, context, schema, **kwargs):
        assert schema is online.SelectedSemanticReview
        calls.append(context)
        source_id = 9999 if len(calls) == 1 else 1
        return schema(dimensions=[dict(name=name, points=maximum, reason='依据真实原文逐项检查',
            evidence=[dict(target=target, source_id=source_id, finding='编号片段提供当前概念的原文定义')])
            for name, maximum in online.RUBRIC.items()], critical_issues=[],
            missing_concepts=[], incorrect_relations=[], repair_instructions=[])
    monkeypatch.setattr(online, 'structured', select)
    plan = online.ResearchPlan(title='基础', scope='基础概念', assumed_background='入门',
        essential_concepts=[str(i) for i in range(6)], search_queries=['a', 'b'],
        project_deliverables=['解释'], checkpoints=['解释', '应用'])
    result = online.evaluate_graph('基础目标', plan, material, chunks, 1)
    assert len(calls) == 2 and calls[1]['selection_errors']
    assert result['passed']
    for dimension in result['semantic']['dimensions']:
        evidence = dimension['evidence'][0]
        assert evidence['chunk'] == 1 and evidence['quote'] == chunks[0]['snippet']


@pytest.mark.parametrize('bad_source', [False, True])
def test_extended_review_evidence_is_fully_validated(monkeypatch, bad_source):
    material, chunks = lesson_material()
    target = material['knowledge']['nodes'][0]['id']
    def complete(instruction, context, **options):
        evidence = [dict(target=target, source_id=1, finding=f'原文支持当前定义的核验记录{i}') for i in range(14)]
        if bad_source:
            evidence[-1]['source_id'] = 99999
        yield json.dumps(dict(dimensions=[dict(name=name, points=maximum, reason='按原文逐项核验', evidence=evidence)
            for name, maximum in online.RUBRIC.items()], critical_issues=[], missing_concepts=[],
            incorrect_relations=[], repair_instructions=[]))
    monkeypatch.setattr(online, 'completion', complete)
    plan = online.ResearchPlan(title='基础', scope='基础概念', assumed_background='入门',
        essential_concepts=[str(i) for i in range(6)], search_queries=['a', 'b'],
        project_deliverables=['解释'], checkpoints=['解释', '应用'])
    if bad_source:
        with pytest.raises(online.GraphEvaluationError, match='证据编号或目标无效'):
            online.evaluate_graph('基础目标', plan, material, chunks, 1)
    else:
        result = online.evaluate_graph('基础目标', plan, material, chunks, 1)
        assert result['passed'] and result['score'] == 100
        for dimension in result['semantic']['dimensions']:
            assert len(dimension['evidence']) == 14
            assert all(e['quote'] == chunks[0]['snippet'] and e['source_sha256'] for e in dimension['evidence'])


def test_source_admission_rejects_fabricated_indices_and_low_quality(monkeypatch):
    pages = {}
    reviews = []
    for index in range(3):
        url = f"https://docs.python.org/3/tutorial/page{index}.html"
        text = "A verifiable continuous educational explanation with a concrete example. " * 8
        pages[url] = {"url": url, "title": "课程", "host": "docs.python.org", "text": text, "authority": "recognized_primary",
                      "sha256": "a" * 64, "retrieved_at": "2026-12-14"}
        reviews.append(online.SourceReview(url=url, teaching_role="基础概念", relevance=40 if index != 1 else 20, instructional_depth=30, verifiability=15,
            rationale="理论与示例充分", excerpt_ids=[1] if index != 2 else [300]))
    monkeypatch.setattr(online, "structured", lambda *args, **kwargs: online.SourceSelection(reviews=reviews, missing_topics=[], coverage_reason="覆盖",
        coverage_score=40, foundations_score=25, project_alignment_score=20))
    chunks, report = online.review_sources("学习目标", type("Plan", (), {"model_dump": lambda self: {}})(), pages)
    assert len(report["accepted"]) == 1 and not report["passed"]
    assert report["rejected"][0]["score"] == 80
    assert report["rejected"][1]["exact_quotes"] is False
    assert all(chunk["snippet"] in pages[chunk["url"]]["text"] for chunk in chunks)


@pytest.mark.parametrize('project', [False, True])
def test_project_source_screening_admits_local_evidence_but_rejects_weak_or_unverified_pages(monkeypatch, project):
    cases = [(22, 14, 14, 'recognized_primary', 1),
             (34, 16, 15, 'recognized_primary', 1),
             (8, 3, 5, 'recognized_primary', 1),
             (40, 30, 15, 'recognized_primary', 999),
             (40, 30, 15, 'requires_review', 1)]
    pages, reviews = {}, []
    for i, (relevance, depth, verifiability, authority, excerpt) in enumerate(cases):
        url = f'https://docs.python.org/page{i}'
        pages[url] = dict(url=url, title=f'局部定义{i}', text='A precise definition with an example. ' * 10,
                          authority=authority, sha256=str(i), host='docs.python.org')
        reviews.append(dict(url=url, teaching_role='一个必要概念的定义', relevance=relevance,
            instructional_depth=depth, verifiability=verifiability, rationale='只负责局部定义与输入输出', excerpt_ids=[excerpt]))
    selection = online.SourceSelection(reviews=reviews, missing_topics=['其他机制仍需核验'], coverage_reason='部分原文',
                                      coverage_score=30, foundations_score=20, project_alignment_score=15)
    monkeypatch.setattr(online, 'structured', lambda *a, **k: selection)
    attrs = dict(model_dump=lambda self: {})
    if project:
        attrs['stages'] = []
    chunks, report = online.review_sources('整理文本并检查结果', type('Plan', (), attrs)(), pages)
    assert len(report['accepted']) == (2 if project else 0)
    assert report['missing_topics'] == ['其他机制仍需核验']
    assert all(c['snippet'] in pages[c['url']]['text'] for c in chunks)
    if project:
        assert report['screening_only']
        assert all(r['admission_threshold'] == 65 for r in report['accepted'])
        assert {r['url'] for r in report['accepted']} == set(list(pages)[:2])
    bank, admitted = [], {}
    online.extend_bank(bank, admitted, chunks, report, project=project)
    assert set(admitted) == {r['url'] for r in report['accepted']}
    assert len(bank) == len(chunks)


@pytest.mark.parametrize('score,threshold,expected', [(64, 0, False), (65, 85, True), (84, 0, True)])
def test_bank_uses_shared_quality_policy_instead_of_record_declared_threshold(score, threshold, expected):
    chunk = dict(url='https://docs.python.org/example', snippet='原文中的真实局部定义', source_sha256='hash')
    record = dict(url=chunk['url'], score=score, admission_threshold=threshold, relevance=22,
        instructional_depth=14, verifiability=14, sha256='hash', exact_quotes=True, authority='recognized_primary')
    bank, accepted = [], {}
    online.extend_bank(bank, accepted, [chunk], {'accepted': [record]}, project=True)
    assert bool(bank) == bool(accepted) == expected
    ordinary = []
    online.extend_bank(ordinary, {}, [chunk], {'accepted': [record]})
    assert not ordinary


def test_collector_can_read_cached_body_and_links_without_downloading_again(monkeypatch):
    pages = {f'https://docs.python.org/{i}': dict(url=f'https://docs.python.org/{i}', title='局部教学原文',
             text='已有真实定义与示例。' * 50, links=[dict(title='必要机制', url='https://docs.python.org/mechanism')]) for i in range(3)}
    calls = []
    def tool(messages, tools):
        calls.append(json.loads(json.dumps(messages)))
        if len(calls) == 1:
            context = json.loads(messages[1]['content'])
            assert context['existing_pages'][0]['text'] == pages['https://docs.python.org/0']['text']
            name, args = 'search_web', {'query': 'precise definition'}
        elif len(calls) == 2:
            name, args = 'read_webpages', {'urls': ['https://docs.python.org/0']}
        else:
            result = json.loads(messages[-1]['content'])['pages'][0]
            assert result['already_read'] and result['text'] and result['links']
            return {'content': '资料已取得'}
        return {'tool_calls': [dict(id=str(len(calls)), type='function', function=dict(name=name, arguments=json.dumps(args)))]}
    monkeypatch.setattr(online, 'tool_completion', tool)
    monkeypatch.setattr(online, 'search_web', lambda *a: [])
    monkeypatch.setattr(online, 'read_page', lambda *a: pytest.fail('must reuse cached page'))
    result = online.collect_sources('解释局部机制', type('Plan', (), {'stages': [], 'model_dump': lambda self: {}})(),
                                    lambda *a: None, existing=pages, feedback=['解释必要机制'])
    assert result == pages and len(calls) == 3


@pytest.mark.parametrize("url", ["file:///etc/passwd", "https://user:pass@example.com/", "http://example.com:8000/"])
def test_web_fetch_rejects_unsafe_schemes_credentials_and_ports(url):
    with pytest.raises(ValueError):
        web_sources.checked_url(url)


def test_web_fetch_rejects_loopback_private_and_mixed_dns(monkeypatch):
    monkeypatch.setattr(web_sources.socket, "getaddrinfo", lambda *args, **kwargs: [(2, 1, 6, "", ("127.0.0.1", 80))])
    with pytest.raises(ValueError):
        web_sources.checked_url("https://example.com/")


def test_research_api_publishes_only_accepted_material_and_isolates_users(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "online.sqlite3")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-secret-not-for-output")
    monkeypatch.delenv("LEARNING_MYSQL_URL", raising=False)
    class ImmediatePool:
        def submit(self, function, *args):
            function(*args)
    monkeypatch.setattr(online_api, "pool", ImmediatePool())
    def build(goal, document_id, progress, save_artifact):
        progress("collecting", "正在抓取真实页面", {"tool": "read_webpages"})
        material, chunks = lesson_material(document_id)
        save_artifact("evaluation", {"score": 97, "passed": True})
        return {"name": "联网资料", "chunks": chunks, "material": {"status": "ready", **material}}
    monkeypatch.setattr(online_api, "build_online_material", build)
    with TestClient(main.app) as client:
        accounts = []
        for name in ("student-one", "student-two"):
            response = client.post("/api/auth/register", json={"username": name, "password": "test-password"})
            accounts.append({"Authorization": "Bearer " + response.json()["data"]["token"]})
        course = client.post("/api/courses", headers=accounts[0], json={"content": "课程"}).json()["data"]["id"]
        base = f"/api/courses/{course}/research"
        response = client.post(base, headers=accounts[0], json={"goal": "学习Python基础并完成项目"})
        assert response.status_code == 202
        job_id = response.json()["data"]["id"]
        response = client.get(base + f"/{job_id}", headers=accounts[0])
        assert response.json()["data"]["status"] == "ready" and "test-secret-not-for-output" not in response.text
        assert client.get(base + f"/{job_id}?full=true", headers=accounts[1]).status_code == 404
        assert len(client.get(f"/api/courses/{course}/documents", headers=accounts[0]).json()["data"]) == 1
        def fail(*args):
            raise ValueError("未通过质量审查")
        monkeypatch.setattr(online_api, "build_online_material", fail)
        response = client.post(base, headers=accounts[0], json={"goal": "再次构建另一个学习目标"})
        failed_id = response.json()["data"]["id"]
        assert client.get(base + f"/{failed_id}", headers=accounts[0]).json()["data"]["status"] == "failed"
        assert len(client.get(f"/api/courses/{course}/documents", headers=accounts[0]).json()["data"]) == 1
