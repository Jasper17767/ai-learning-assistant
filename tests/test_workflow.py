from fastapi.testclient import TestClient
from app import main

def test_learning_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "test.sqlite3")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("LEARNING_RETRIEVAL", raising=False)
    c = TestClient(main.app)
    assert c.get("/").status_code == 200
    assert c.get("/api/courses").status_code == 401
    def register(name):
        result=c.post("/api/auth/register", json={"username":name,"password":"sample-password"})
        assert result.status_code==200
        return {"Authorization":"Bearer "+result.json()["data"]["token"]}
    a,b=register("learner"),register("other")
    def call(method,path,**kwargs):
        r=c.request(method,"/api"+path,headers=a,**kwargs)
        assert r.status_code==200, r.text
        return r.json()["data"]
    cid=call("POST","/courses",json={"content":"Algorithms"})["id"]
    prefix=f"/courses/{cid}"
    doc=call("POST",prefix+"/documents",files={"file":("lesson.md",b"# Sorting\nMerge sort splits and merges sorted sequences.")})
    assert doc["chunks"]==1
    assert c.get("/api"+prefix+"/documents",headers=b).status_code==404
    sid=call("POST","/sessions",json={"course_id":cid,"content":"Revision"})["id"]
    messages=f"/sessions/{sid}/messages"
    result=call("POST",messages,json={"content":"merge sort"})
    assert result["citations"][0]["document"]=="lesson.md"
    assert call("POST",messages,json={"content":"photosynthesis"})["type"]=="无法确认"
    assert c.post("/api"+messages,headers=b,json={"content":"merge sort"}).status_code==404
    ex=call("POST","/exercises/generate",json={"course_id":cid,"content":"merge sort","version":"B"})
    call("POST",f"/exercises/{ex['id']}/answer",json={"content":"It splits sequences"})
    goal=call("POST","/goals",json={"course_id":cid,"content":"merge sort"})
    path=call("PUT",f"/goals/{goal['id']}/path",json={"done":[1]})
    assert path["nodes"][0]["status"]=="done"
    assert call("GET",prefix+"/records")["message_count"]==2
    call("DELETE",prefix+"/documents/"+str(doc["id"]))
    assert call("GET",messages)[0]["citations"][0]["document"]=="lesson.md"
    assert call("GET",prefix+"/documents")==[]
    assert b"vue-app.js" in c.get("/").content
    assert c.get("/assets/vue.runtime.js").status_code==200
    call("POST",prefix+"/documents",files={"file":("lesson.md",b"# Sorting\nMerge sort splits and merges sorted sequences.")})
    objective=call("POST","/exercises/generate",json={"course_id":cid,"content":"merge sort","format":"objective","version":"A"})
    assert "key" not in objective
    result=call("POST",f"/exercises/{objective['id']}/answer",json={"content":"0"})
    assert result["score"]==100
    result=call("POST",f"/exercises/{objective['id']}/answer",json={"content":"2"})
    assert result["score"]==0
    graph=call("GET",f"/graphs/profile/{cid}")
    assert graph["nodes"][1]["mastery"] is None and graph["version"]>0
    proposal=call("POST",f"/goals/{goal['id']}/replan",json={})
    assert proposal["order"]==[1]
    assert c.put(f"/api/goals/{goal['id']}/path",headers=a,json={"version":1}).status_code==409

def test_login_and_invalid_session(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "auth.sqlite3")
    with TestClient(main.app) as c:
        auth="/api/auth/"
        payload={"username":"学习者","password":"test-password"}
        assert c.post(auth+"register",json=payload).status_code==200
        assert c.post(auth+"register",json=payload).status_code==409
        assert c.post(auth+"login",json={**payload,"password":"wrong-password"}).status_code==401
        assert c.get("/api/courses",headers={"Authorization":"Bearer stale"}).status_code==401
        response=c.post(auth+"login",json=payload)
        assert response.status_code==200
        token=response.json()["data"]["token"]
        assert c.get("/api/courses",headers={"Authorization":"Bearer "+token}).status_code==200

def test_retrieval_skips_heading_and_toc(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "retrieval.sqlite3")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("LEARNING_RETRIEVAL", raising=False)
    c = TestClient(main.app)
    token = c.post("/api/auth/register", json={"username":"retr","password":"sample-password"}).json()["data"]["token"]
    h = {"Authorization":"Bearer "+token}
    cid = c.post("/api/courses", headers=h, json={"content":"机器学习"}).json()["data"]["id"]
    body = ("# 目录\n\n1.1 什么是机器学习\n第一部分：机器学习概述\n\n"
            "# 1.1 什么是机器学习\n\n机器学习是人工智能的一个分支，它让计算机在没有显式编程的情况下，通过从数据中学习规律来完成预测或决策任务。")
    c.post(f"/api/courses/{cid}/documents", headers=h, files={"file":("lesson.md", body.encode())})
    sid = c.post("/api/sessions", headers=h, json={"course_id":cid,"content":"复习"}).json()["data"]["id"]
    result = c.post(f"/api/sessions/{sid}/messages", headers=h, json={"content":"什么是机器学习"}).json()["data"]
    snippets = "".join(cit["snippet"] for cit in result["citations"])
    assert "从数据中学习" in snippets


def test_docx_reupload_indexes_table_for_rag(tmp_path, monkeypatch):
    from hashlib import sha256
    from io import BytesIO
    from docx import Document

    monkeypatch.setattr(main, "DB", tmp_path / "docx.sqlite3")
    monkeypatch.delenv("LEARNING_MYSQL_URL", raising=False)
    monkeypatch.delenv("LEARNING_RETRIEVAL", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    heading = "1.2 机器学习的三大类型"
    types = ("监督学习", "无监督学习", "强化学习")
    word = Document()
    word.add_heading(heading, level=2)
    word.add_paragraph("for learning_type in types:")
    word.add_paragraph("    print(learning_type)")
    word.add_paragraph("")
    table = word.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "类型"
    table.rows[0].cells[1].text = "典型任务"
    for learning_type, task in zip(types, ("分类", "聚类", "决策")):
        type_cell, task_cell = table.add_row().cells
        type_cell.text, task_cell.text = learning_type, task
    raw = BytesIO()
    word.save(raw)
    data = raw.getvalue()
    name = "课程资料.docx"

    with TestClient(main.app) as client:
        login = client.post("/api/auth/register", json={"username": "docx-test", "password": "sample-password"})
        headers = {"Authorization": "Bearer " + login.json()["data"]["token"]}
        course = client.post("/api/courses", headers=headers, json={"content": "课程"})
        cid = course.json()["data"]["id"]
        url = f"/api/courses/{cid}/documents"
        with main.db() as connection:
            uid = connection.execute("SELECT id FROM users").fetchone()["id"]
            doc_id = main.put(connection, uid, "document", {
                "name": name, "sha": sha256(data).hexdigest(),
                "chunks": [{"section": heading, "snippet": heading}],
            }, cid)

        refreshed = client.post(url, headers=headers, files={"file": (name, data)})
        assert refreshed.status_code == 200, refreshed.text
        assert refreshed.json()["data"]["id"] == doc_id
        assert client.post(url, headers=headers, files={"file": (name, data)}).status_code == 409
        docs = client.get(url, headers=headers).json()["data"]
        assert len(docs) == 1

        session = client.post("/api/sessions", headers=headers, json={"course_id": cid, "content": "复习"})
        sid = session.json()["data"]["id"]
        answer = client.post(f"/api/sessions/{sid}/messages", headers=headers, json={
            "content": "机器学习有哪些类型",
        })
        assert answer.status_code == 200, answer.text
        source = answer.json()["data"]["citations"][0]
        assert source["document_id"] == doc_id
        assert source["section"] == f"{heading} · 表 1"
        assert source["snippet"].splitlines()[1:] == [
            "类型 | 典型任务", "监督学习 | 分类", "无监督学习 | 聚类", "强化学习 | 决策",
        ]
        block = client.get(f"/api/courses/{cid}/blocks", headers=headers).json()["data"][0]
        reading = client.get(f"/api/courses/{cid}/blocks/{block['id']}/reading", headers=headers)
        assert reading.status_code == 200, reading.text
        assert reading.json()["data"] == [{
            "document_id": doc_id, "document": name, "section": heading, "first_chunk": 1, "last_chunk": 4,
            "text": f"{heading}\nfor learning_type in types:\n    print(learning_type)\n\n{source['snippet']}",
        }]


def test_checkpoint_blocks_gate_progress_and_record_formative_feedback(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(main, "DB", tmp_path / "blocks.sqlite3")
    for name in ("DEEPSEEK_API_KEY", "LEARNING_MYSQL_URL", "LEARNING_RETRIEVAL", "LEARNING_DEBUG_UNLOCK"):
        monkeypatch.delenv(name, raising=False)
    with TestClient(main.app) as client:
        def register(name):
            result = client.post("/api/auth/register", json={"username": name, "password": "sample-password"})
            return {"Authorization": "Bearer " + result.json()["data"]["token"]}

        headers, other = register("blocks"), register("other-blocks")

        def call(method, path, **kwargs):
            response = client.request(method, "/api" + path, headers=headers, **kwargs)
            assert response.status_code == 200, response.text
            return response.json()["data"]

        cid = call("POST", "/courses", json={"content": "排序"})["id"]
        base = f"/courses/{cid}"
        data = ("# 拆分序列\n\n将原序列递归分成两个规模更小的子序列。\n\n"
                "# 合并序列\n\n每次比较两个有序子序列的首元素，取较小者。").encode()
        call("POST", base + "/documents", files={"file": ("lesson.md", data)})
        blocks = call("GET", base + "/blocks")
        first, second = blocks
        assert [b["status"] for b in blocks] == ["current", "locked"]
        assert "citations" not in second and "checkpoint" not in second
        first_path, second_path = (base + "/blocks/" + b["id"] for b in blocks)
        assert client.get("/api" + base + "/blocks", headers=other).status_code == 404
        assert client.post("/api" + first_path + "/checkpoint", headers=other,
                           json={"content": "越权回答"}).status_code == 404
        assert client.post("/api" + second_path + "/checkpoint", headers=headers,
                           json={"content": "提前回答"}).status_code == 409
        assert client.post("/api" + second_path + "/help", headers=headers,
                           json={"mode": "quiz"}).status_code == 409
        assert client.get("/api" + second_path + "/help", headers=headers).status_code == 409
        assert client.get("/api" + first_path + "/help", headers=other).status_code == 404

        monkeypatch.setenv("LEARNING_DEBUG_UNLOCK", "1")
        debug_blocks = call("GET", base + "/blocks")
        assert [b["id"] for b in debug_blocks] == [first["id"], second["id"]]
        assert [b["status"] for b in debug_blocks] == ["current", "current"]
        assert debug_blocks[1]["debug_unlocked"] and debug_blocks[1]["last_attempt"] is None
        assert "首元素" in call("GET", second_path + "/reading")[0]["text"]
        assert call("GET", second_path + "/help") == []
        assert client.get("/api" + second_path + "/reading", headers=other).status_code == 404
        monkeypatch.delenv("LEARNING_DEBUG_UNLOCK")
        assert call("GET", base + "/blocks")[1] == second
        assert client.get("/api" + second_path + "/reading", headers=headers).status_code == 409

        def answer(text):
            return call("POST", first_path + "/checkpoint", json={"content": text})[0]["last_attempt"]

        unavailable = answer("先拆分序列")
        assert unavailable["assessment"]["status"] == "unavailable"
        assert call("GET", base + "/blocks")[1]["status"] == "locked"
        assert client.post("/api" + first_path + "/review", headers=headers,
                           json={"attempt_id": unavailable["id"]}).status_code == 422

        def grader(instruction, context, **kwargs):
            assert "检查点评估" in instruction and context["sources"]
            sufficient = "并给出原文" in context["answer"]
            yield json.dumps({
                "accuracy": 90, "reasoning": 90 if sufficient else 30,
                "evidence": 90 if sufficient else 30, "mastered": True,
                "feedback": "能说明递归的作用。" if sufficient else "请给出原文依据。",
                "next_step": "核对终止条件。",
            })

        monkeypatch.setattr(main, "agent_model", lambda: grader)
        draft = answer("先拆分序列")
        assert draft["assessment"]["status"] == "retry"
        assert answer("先拆分序列")["id"] == draft["id"]
        updated = answer("递归得到规模更小的子序列。")
        assert call("GET", base + "/blocks")[1]["status"] == "locked"
        assert client.post("/api" + first_path + "/review", headers=headers,
                           json={"attempt_id": draft["id"]}).status_code == 409
        assert client.post("/api" + first_path + "/review", headers=headers,
                           json={"attempt_id": updated["id"]}).status_code == 422
        monkeypatch.setattr(main, "agent_model", lambda: None)
        help_result = call("POST", first_path + "/help", json={"mode": "quiz", "source_index": 0})
        assert "[1]" in help_result["content"]
        assert help_result["citations"][0]["section"] == "拆分序列"
        assert help_result["quote"] == help_result["citations"][0]
        assert help_result["question"] == "练一小题"
        model_contexts = []

        def model(instruction, context, **kwargs):
            model_contexts.append(context)
            yield "请先核对子序列的规模 [1]。" if len(model_contexts) == 1 else "无效来源 [5]"

        monkeypatch.setattr(main, "agent_model", lambda: model)
        guided = call("POST", first_path + "/help", json={"mode": "explain", "source_index": 0})
        assert guided["content"] == "请先核对子序列的规模 [1]。"
        assert model_contexts[0]["last_answer"] == "递归得到规模更小的子序列。"
        assert list(model_contexts[0]["sources"]) == [1]
        rejected = call("POST", first_path + "/help", json={"mode": "explain", "question": "为什么要继续拆分？"})
        assert "[1]" in rejected["content"] and "[5]" not in rejected["content"]
        assert model_contexts[1]["history"][-1] == {"question": guided["question"], "reply": guided["content"]}
        assert model_contexts[1]["question"] == "为什么要继续拆分？"
        assert call("GET", first_path + "/help") == [help_result, guided, rejected]
        monkeypatch.setattr(main, "agent_model", lambda: grader)
        passed = answer("递归得到规模更小的子序列，并给出原文定义。")
        assert passed["assessment"]["status"] == "passed"
        assert [block["status"] for block in call("GET", base + "/blocks")] == ["done", "current"]
        completed = call("POST", first_path + "/review",
                         json={"attempt_id": passed["id"], "reflection": "还需要核对终止条件。"})
        assert [b["status"] for b in completed] == ["done", "current"]
        assert call("GET", second_path + "/help") == []
        assert completed[0]["last_attempt"]["reflection"] == "还需要核对终止条件。"
        assert call("GET", base + "/blocks") == completed
        assert client.post("/api" + first_path + "/checkpoint", headers=headers,
                           json={"content": "重复作答"}).status_code == 409
        records = call("GET", base + "/records")
        assert len(records["checkpoint_attempts"]) == 4 and records["attempts"] == []
        profile = call("GET", f"/graphs/profile/{cid}")
        assert profile["behavior"]["checkpoint_reviews"] == 1
        assert profile["behavior"]["block_help"] == 3
        topic = next(node for node in profile["nodes"] if node["type"] == "topic")
        assert topic["assessment"]["origin"] == "checkpoint" and topic["assessment"]["score"] == 90


def test_studio_cards_restore_feedback_and_model_code_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "cards.sqlite3")
    for key in ("DEEPSEEK_API_KEY", "LEARNING_MYSQL_URL", "LEARNING_RETRIEVAL"):
        monkeypatch.delenv(key, raising=False)
    with TestClient(main.app) as client:
        def register(username):
            result = client.post("/api/auth/register", json={"username": username, "password": "test-password"})
            return {"Authorization": "Bearer " + result.json()["data"]["token"]}

        headers, other = register("card-learner"), register("other-learner")

        def call(method, path, **kwargs):
            response = client.request(method, "/api" + path, headers=headers, **kwargs)
            assert response.status_code == 200, response.text
            return response.json()["data"]

        cid = call("POST", "/courses", json={"content": "Algorithms"})["id"]
        prefix = f"/courses/{cid}"
        call("POST", prefix + "/documents", files={
            "file": ("lesson.md", b"# Sorting\nMerge sort recursively divides sequences and merges the sorted results."),
        })
        block = call("GET", prefix + "/blocks")[0]
        session = call("POST", "/sessions", json={"course_id": cid, "content": "Cards"})["id"]
        cards = f"/sessions/{session}/cards"
        explain = call("POST", cards, json={"kind": "explain", "block_id": block["id"]})
        assert "Merge sort" in explain["content"] and explain["citations"][0]["document"] == "lesson.md"
        comparison = call("POST", cards, json={"kind": "compare", "content": "Merge sort", "against": "Photosynthesis"})
        assert "缺少以下概念的课程依据：Photosynthesis" in comparison["content"]
        practice = call("POST", cards, json={"kind": "practice", "block_id": block["id"], "format": "objective"})
        assert "key" not in practice["exercise"]
        call("POST", f"/exercises/{practice['exercise']['id']}/answer", json={"content": "0"})
        note = call("POST", cards, json={"kind": "note", "content": "Have another look at the merge step."})
        code = call("POST", cards, json={"kind": "code"})
        code_path = f"/api{cards}/{code['id']}/code"
        edit = {"language": "Python", "code": "print(int(input()) + 2)", "inputs": "3",
                "revision": code["revision"], "analyze": True}
        assert client.put(code_path, headers=headers, json=edit).status_code == 503
        assert client.get("/api" + cards, headers=other).status_code == 404

        def model(instruction, context, **kwargs):
            assert "不要声称已经运行" in instruction
            assert context == {"language": edit["language"], "code": edit["code"], "input": "3"}
            yield '{"status":"output","result":"5","explanation":"将输入转为整数后加二。"}'

        monkeypatch.setattr(main, "agent_model", lambda: model)
        result = client.put(code_path, headers=headers, json=edit)
        assert result.status_code == 200, result.text
        assert result.json()["data"]["analysis"]["result"] == "5"
        assert client.put(code_path, headers=headers, json=edit).status_code == 409
        restored = call("GET", cards)
        assert [card["id"] for card in restored] == [explain["id"], comparison["id"], practice["id"],
                                                     note["id"], code["id"]]
        assert restored[2]["feedback"]["score"] == 100
        assert restored[-1]["inputs"] == "3" and restored[-1]["analysis"]["status"] == "output"
