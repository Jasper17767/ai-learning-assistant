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
