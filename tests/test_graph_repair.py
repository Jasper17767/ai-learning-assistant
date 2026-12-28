from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from app import online_learning as m
from app import project_path as p


def test_thresholds():
    review = SimpleNamespace(critical_issues=[],missing_concepts=[],incorrect_relations=[])
    assert m.meets_standard(True,True,90,[],review)
    assert not m.meets_standard(True,True,89,[],review)
    assert not m.meets_standard(False,True,95,[],review)
    assert not m.meets_standard(True,False,100,[],review)
    assert not m.meets_standard(True,True,98,["evidence"],review)
    review.incorrect_relations = ["方向错误"]
    assert not m.meets_standard(True,True,99,[],review)


def test_project_repair(monkeypatch):
    plan = SimpleNamespace(title="分类", stages=[], model_dump=lambda: {})
    monkeypatch.setattr(p, "design", lambda *args: plan)
    chunks, accepted = [], []
    for i in ("a","b"):
        url = "https://example.org/" + i
        chunks.append(dict(url=url, section="test", snippet=i*80, source_sha256=i))
        accepted.append(dict(url=url, sha256=i, score=88, exact_quotes=True, authority="recognized_primary"))
    report = dict(score=76, accepted=accepted, missing_topics=["跨任务对比"])
    bank = []
    m.extend_bank(bank, {}, chunks * 2, report)
    assert bank == chunks
    search = Mock(return_value={"a": {}, "b": {}})
    monkeypatch.setattr(m,"collect_sources",search)
    monkeypatch.setattr(m,"review_sources",lambda *a: (chunks,report))
    graphs = [SimpleNamespace(concepts=[SimpleNamespace(sources=[1,2])],model_dump=lambda: {}) for _ in range(3)]
    propose = Mock(side_effect=graphs)
    monkeypatch.setattr(p,"propose",propose)
    monkeypatch.setattr(p,"audit_graph",lambda *args: {})
    def result(score, bad):
        return dict(score=score, passed=not bad and score>=90, shortfalls=[],
            structural=dict(passed=True, checks={}),
            semantic=dict(incorrect_relations=bad, critical_issues=[], missing_concepts=[],
                          repair_instructions=[], dimensions=[]))
    monkeypatch.setattr(m,"evaluate_graph",Mock(side_effect=[
        result(98,["错边"]), result(78,["错边"]), result(95,[])]))
    log = {}
    out = m.repair_project("分类",1,lambda *a: None,log.__setitem__,{"level":1})
    assert out["material"]["status"]=="ready"
    assert search.call_count==1 and "错边" in propose.call_args_list[1].args[-3]
    assert propose.call_args_list[2].args[-1] is graphs[0]
    assert log["repair_status"]["scores"]==[98,78,95]
    monkeypatch.setattr(m,"review_sources",lambda *a: (chunks[:1],report))
    from test_project_path import sample
    monkeypatch.setattr(p, "design", lambda *args: sample(False)[1])
    draft = m.repair_project("分类",1,lambda *a: None,log.__setitem__,{"level":1})
    assert draft["publication"]["mode"]=="outline" and not draft["web_sources"]
    assert propose.call_count==3 and len(log["attempts"])==6


@pytest.mark.parametrize("seg", [False, True])
def test_review_to_patch_to_publish(monkeypatch, seg):
    from test_project_path import sample, INTAKE
    graph, plan, sources = sample(seg)
    goal = "街景分割" if seg else "手写数字分类"
    pages = {}
    for src in sources:
        url = "https://example.org/" + str(src["id"])
        pages[url] = dict(url=url, title=goal, text=src["text"], authority="recognized_primary",
                          sha256=str(src["id"]))
    search = Mock(return_value=pages)
    monkeypatch.setattr(m, "collect_sources", search)
    patched = []
    def model(prompt, context, schema, **kw):
        if schema is p.ProjectPlan:
            return plan
        if schema is m.SourceSelection:
            return schema(reviews=[dict(url=url, teaching_role="定义", relevance=40,
                instructional_depth=30,verifiability=15,rationale="内容明确",excerpt_ids=[1]) for url in pages],
                missing_topics=["额外跨任务对比"],coverage_reason="缺少扩展",coverage_score=36,
                foundations_score=25,project_alignment_score=20)
        if schema is p.Mapped:
            return graph
        if schema is p.GroundingReview:
            return schema(missing_sources=[], repair=[])
        if schema is p.RepairPatch:
            assert "修改首个节点" in context["repair"]
            patched.append(True)
            return schema(update_concepts=[graph.concepts[0].model_copy(update={"need":"解释画面中每个位置的数值"})])
        assert schema is m.SemanticReview
        return schema(dimensions=[dict(name=k,points=v if patched or k!="concept_quality" else 7,
            reason="检查定义") for k,v in m.RUBRIC.items()],critical_issues=[], missing_concepts=[],
            incorrect_relations=[],repair_instructions=[] if patched else ["修改首个节点"])
    monkeypatch.setattr(m,"structured",model)
    monkeypatch.setattr(p,"structured",model)
    log = {}
    result = m.build_online_material(goal,1,lambda *a: None,log.__setitem__,INTAKE)
    assert result["material"]["status"]=="ready"
    assert log["source_review"]["score"]==96 and log["source_review"]["missing_topics"]
    assert search.call_count==1 and log["repair_status"]["scores"]==[97,100]
    assert log["attempts"][0]["evaluation"]["shortfalls"]==["concept_quality"]
    assert log["attempts"][1]["candidate"]["concepts"][0]["need"]=="解释画面中每个位置的数值"


@pytest.mark.parametrize("case", ["low", "audit", "offline"])
def test_round_limit_opens_session(case, tmp_path, monkeypatch):
    from test_project_path import sample, INTAKE
    from app import online_api, main
    from fastapi.testclient import TestClient
    graph, plan, sources = sample(False)
    monkeypatch.setattr(main, "DB", tmp_path / "round6.sqlite3")
    monkeypatch.delenv("LEARNING_MYSQL_URL", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    monkeypatch.setattr(online_api.pool, "submit", lambda f,*args: f(*args))
    monkeypatch.setattr(p, "design", lambda *args: plan)
    chunks = [dict(url=f"https://example.org/{s['id']}",section="资料",snippet=s["text"],
                   source_sha256=str(s["id"])) for s in sources]
    report = dict(accepted=[dict(url=c["url"],sha256=c["source_sha256"],score=95,exact_quotes=True,
                                 authority="recognized_primary") for c in chunks],missing_topics=[])
    monkeypatch.setattr(m, "collect_sources", Mock(return_value={},side_effect=TimeoutError if case=="offline" else None))
    monkeypatch.setattr(m, "review_sources",lambda *args:(chunks,report))
    monkeypatch.setattr(p, "propose",lambda *args:graph)
    monkeypatch.setattr(p, "structured",lambda *args,**kw:p.GroundingReview(
        missing_sources=["缺少原文"] if case=="audit" else [],repair=[]))
    scores = iter([77,88,79,75,76,78])
    def evaluate(*args):
        return dict(score=next(scores),passed=False,shortfalls=[],structural=dict(passed=True,checks={}),
                    semantic=dict(incorrect_relations=["待核验的边"],critical_issues=[],missing_concepts=[],
                                  repair_instructions=[],dimensions=[]))
    monkeypatch.setattr(m,"evaluate_graph",evaluate)
    with TestClient(main.app) as client:
        token=client.post("/api/auth/register",json=dict(username="learner",password="test-pass")).json()["data"]["token"]
        client.headers["Authorization"]="Bearer "+token
        j=client.post("/api/projects",json={"goal":"图片分类学习","intake":INTAKE}).json()["data"]
        job=client.get(f"/api/courses/{j['course_id']}/research/{j['id']}").json()["data"]
        assert job["status"]=="ready",job["message"]
        pub=job["publication"]
        assert pub["rounds"]==6 and pub["issues"] and "待核验" in job["message"]
        assert pub["mode"]==("outline" if case=="offline" else "candidate")
        if case=="low":
            assert pub["selected_round"]==2 and job["evaluation"]["score"]==88
            assert not job["evaluation"]["passed"]
        state=client.get(f"/api/sessions/{job['session_id']}/learning-state").json()["data"]
        assert len(state["sections"])==3 and len(state["tasks"])==2
