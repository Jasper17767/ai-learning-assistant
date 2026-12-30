import json
import pytest
from fastapi.testclient import TestClient
from app import main, online_api
from app.project_path import Intake, Mapped, ProjectPlan, assemble
from app.pedagogy import intent_of
from app.online_learning import structural_review

INTAKE = dict(python="初次接触", vision="刚开始", pixels="还不确定", validation="只看训练成绩", style="先看例子")


def sample(seg):
    names = ["像素", "像素标注" if seg else "图像类别", "张量", "预测区域" if seg else "分类得分",
             "独立测试", "交并比" if seg else "准确率"]
    stages = [dict(title=title, problem="观察这张图，你想标出哪些位置？" if seg else "观察这张图，你希望得到什么答案？",
                   output="一份可检查的结果", activity="比较图片和真实答案", check="换一张图片，你会怎么做？",
                   path=path, criteria=["输入可检查", "结果能解释"])
              for title, path in [("查看输入和标注",""),("生成预测结果","predict.py"),("检查新样本表现","evaluate.py")]]
    plan = ProjectPlan(title="图像实验", scope="视觉", assumed_background="入门", essential_concepts=names,
                       search_queries=["image","data"], project_deliverables=["预测结果"], checkpoints=["检查输入","检查输出"], stages=stages)
    sources = [dict(id=i+1, text=f"这是教学示例，用于理解{name}在视觉任务中的含义。") for i,name in enumerate(names)]
    graph = Mapped(concepts=[dict(id=str(i), label=n, summary=sources[i]["text"], quote=sources[i]["text"],
        need="用于解释这个阶段的产出", sources=[i+1],stage=1+i//2) for i,n in enumerate(names)],
        relations=[dict(source=str(i),target=str(i+1),type="prerequisite",reason="样例中的必要基础",sources=[i+1]) for i in (0,2,4)])
    return graph,plan,sources


def test_bad_quote_and_backwards_edges():
    g,p,s=sample(True)
    g.concepts[0].quote="另一份无关资料的原文"
    with pytest.raises(ValueError, match="依据"):
        assemble(g,p,s,1)
    g,p,s=sample(False)
    g.relations[0].source="4"
    with pytest.raises(ValueError, match="之前"):
        assemble(g,p,s,1)


def test_quote_may_match_any_cited_source_without_changing_citations():
    graph, plan, sources = sample(False)
    graph.concepts[0].sources = [2, 1]
    result = assemble(graph, plan, sources, 1)
    node = next(n for n in result['knowledge']['nodes'] if n['label'] == graph.concepts[0].label)
    assert node['quote_chunk'] == 1
    assert {ref['chunk'] for ref in node['sources']} == {1, 2}
    assert graph.concepts[0].sources == [2, 1]
    graph.concepts[0].sources = [2]
    with pytest.raises(ValueError, match='依据'):
        assemble(graph, plan, sources, 1)


@pytest.mark.parametrize("goal", ["学习手写数字识别", "道路图像分割"])
def test_publish_and_dialogue(tmp_path,monkeypatch,goal):
    monkeypatch.setattr(main, "DB", tmp_path / "project.sqlite3")
    monkeypatch.delenv("LEARNING_MYSQL_URL", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    monkeypatch.setattr(online_api.pool,"submit",lambda f,*args: f(*args))
    def build(goal,did,progress,save_artifact,intake):
        g,p,s=sample("分割" in goal)
        save_artifact("plan",p.model_dump())
        mat=assemble(g,p,s,did)
        chunks=[dict(snippet=r["text"], section="正文",url="https://example.org",source_sha256="fixture") for r in s]
        assert structural_review(mat,chunks,did)["passed"]
        return dict(name=goal,goal=goal,chunks=chunks,material={"status":"ready",**mat},project_brief=p.model_dump())
    monkeypatch.setattr(online_api,"build_online_material",build)
    def mock(instruction,context,**kw):
        if "证据评估器" in instruction:
            yield json.dumps({"intent":"answer","evidence":[dict(concept_id=key,dimension=d,source="dialogue",
                score=95,quote=context["student"],reason="解释了输入和输出") for key in context["section"]["concept_ids"]
                for d in context["section"]["weights"]]})
        elif "项目式引导学习导师" in instruction:
            action=context["decision"]["action"]
            yield json.dumps(dict(action=action,content="从图中选一个位置，你会如何描述它？",target_concepts=[],citations=[1]))
    monkeypatch.setattr(main,"agent_model",lambda:mock)
    with TestClient(main.app) as client:
        token=client.post("/api/auth/register",json=dict(username="learner",password="test-pass")).json()["data"]["token"]
        client.headers["Authorization"]="Bearer "+token
        job=client.post("/api/projects",json={"goal":goal,"intake":INTAKE}).json()["data"]
        job=client.get(f"/api/courses/{job['course_id']}/research/{job['id']}").json()["data"]
        assert job["status"]=="ready",job["message"]
        base=f"/api/sessions/{job['session_id']}"
        state=client.get(base+"/learning-state").json()["data"]
        assert state["intake"]["pace"]=="分步引导" and not state["evidence"]
        assert [s["programming"] for s in state["sections"]]==[False,True,True]
        assert len(state["tasks"])==2 and state["sections"][1]["status"]=="locked"
        for i,question in enumerate(["张量是什么？","我能解释图像的输入和输出","这是我的第一个验证答案","这是我的第二个验证答案"]):
            state=client.post(base+"/guided/messages",json=dict(request_id=f"example-{i}",content=question,
                version=state["version"],workspace_version=0)).json()["data"]
            t=state["turns"][-1]
            assert t["status"]=="done"
            if not i:
                assert t["intent"]=="question" and t["reply"]["action"]=="explain" and not state["evidence"]
        assert state["active_section"]==state["sections"][1]["id"]


def test_intent():
    assert intent_of("我没听懂，能慢一点吗")=="slow"
    assert intent_of("代码报错怎么办？")=="debug"
    assert intent_of("能举个例子吗？")=="example"
    assert intent_of("下一步")=="advance"


def test_project_api_retains_account_failure_without_publishing(tmp_path, monkeypatch):
    from app.model import ModelServiceError
    monkeypatch.setattr(main, 'DB', tmp_path / 'account-error.sqlite3')
    monkeypatch.delenv('LEARNING_MYSQL_URL', raising=False)
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'private-test-key')
    monkeypatch.setattr(online_api.pool, 'submit', lambda f, *args: f(*args))
    def build(*args, **kwargs):
        error = ModelServiceError(402, 'deepseek')
        error.stage = 'supplement'
        raise error
    monkeypatch.setattr(online_api, 'build_online_material', build)
    with TestClient(main.app) as client:
        token = client.post('/api/auth/register', json=dict(username='learner', password='test-pass')).json()['data']['token']
        client.headers['Authorization'] = 'Bearer ' + token
        job = client.post('/api/projects', json=dict(goal='整理文本并核对结果', intake=INTAKE)).json()['data']
        saved = client.get(f'/api/courses/{job["course_id"]}/research/{job["id"]}').json()['data']
        assert saved['status'] == 'failed' and saved['failure']['code'] == 'model_insufficient_balance'
        assert saved['failure']['stage'] == 'supplement' and saved['failure']['retryable'] is False
        assert '余额不足' in saved['message'] and 'private-test-key' not in json.dumps(saved)
        assert not saved.get('session_id')


def test_plan_does_not_wrap_or_retry_account_failure(monkeypatch):
    from app import model, online_learning, project_path
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise model.ModelServiceError(402, 'deepseek')
        yield
    monkeypatch.setattr(online_learning, 'completion', fail)
    with pytest.raises(model.ModelServiceError):
        project_path.design('整理文本并核对结果', INTAKE)
    assert len(calls) == 1


def test_plan_can_start_with_code_but_requires_safe_practice_paths():
    _, plan, _ = sample(False)
    data = plan.model_dump()
    data['stages'][0]['path'] = 'inspect.py'
    assert ProjectPlan.model_validate(data).stages[0].path == 'inspect.py'
    data['stages'][0]['path'] = '../inspect.py'
    with pytest.raises(ValueError):
        ProjectPlan.model_validate(data)
    for stage in data['stages']:
        stage['path'] = ''
    with pytest.raises(ValueError, match='至少包含一个'):
        ProjectPlan.model_validate(data)


def test_plan_generation_excludes_known_artifacts_and_retries_mapping(monkeypatch):
    from app import online_learning as online, project_path
    _, plan, _ = sample(False)
    draft = plan.model_dump(exclude={'code_workflow', 'core_graph'})
    workflow = {'blocks': [{'id': f'b{i}', 'title': s.title} for i, s in enumerate(plan.stages)]}
    for stage in draft['stages']:
        stage.pop('title')
    draft['stages'] = {f'stage_{i}': stage for i, stage in enumerate(draft['stages'])}
    core = {'concepts': [{'id': 'existing'}]}
    calls = []
    def completion(prompt, context, **options):
        calls.append(context)
        schema = json.loads(prompt.split('JSON 对象：', 1)[1])
        assert 'code_workflow' not in schema['properties']
        assert 'core_graph' not in schema['properties']
        assert schema['additionalProperties'] is False
        output = json.loads(json.dumps(draft))
        if len(calls) == 1:
            output['stages']['不存在的阶段键'] = output['stages'].pop('stage_0')
        else:
            output['stages'] = dict(reversed(list(output['stages'].items())))
        yield json.dumps(output)
    monkeypatch.setattr(online, 'completion', completion)
    result = project_path.design('整理文本并检验结果', INTAKE, workflow, core, ['上次计划错误'])
    assert len(calls) == 2
    assert calls[0]['validation_errors'] == ['上次计划错误']
    assert 'stage_0' in calls[1]['format_errors'][0]
    assert result.code_workflow == workflow and result.core_graph == core
    assert [s.title for s in result.stages] == [s.title for s in plan.stages]
    assert isinstance(result, online.ResearchPlan)


def test_plan_generation_stops_after_three_requests(monkeypatch):
    from app import online_learning as online, project_path
    calls = []
    def completion(*args, **kwargs):
        calls.append(1)
        yield '{"title":'
    monkeypatch.setattr(online, 'completion', completion)
    with pytest.raises(project_path.PlanGenerationError, match='教学计划生成失败'):
        project_path.design('整理文本并检验结果', INTAKE)
    assert len(calls) == 3
