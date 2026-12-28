import json
from io import BytesIO

import pytest
from docx import Document
from fastapi.testclient import TestClient

from app import main


@pytest.mark.parametrize("model_available", [False, True])
def test_cover_and_front_matter_cannot_become_required_units(tmp_path, monkeypatch, model_available):
    monkeypatch.setattr(main, "DB", tmp_path / "front-matter.sqlite3")
    for name in ("DEEPSEEK_API_KEY", "LEARNING_MYSQL_URL", "LEARNING_RETRIEVAL"):
        monkeypatch.delenv(name, raising=False)

    def model(instruction, context, **kwargs):
        if "知识提取" in instruction:
            yield json.dumps({"concepts": [{"id": "cover", "label": "机器学习实战教程",
                                            "summary": "教程封面", "sources": [1, 2]}]})
        else:
            yield json.dumps({"lessons": [{
                "title": "手写数字识别入门", "stage": "入门", "minutes": 5, "concepts": ["cover"],
                "objective": "了解课程", "hook": "工程能做什么？", "activity": "阅读资料",
                "checkpoint": "说明教程介绍的概念", "exit_ticket": "写下阅读结果",
            }]})

    if model_available:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
        monkeypatch.setattr(main, "completion", model)

    word = Document()
    word.add_paragraph("机器学习实战教程")
    table = word.add_table(rows=3, cols=2)
    for row, (key, value) in zip(table.rows, [("教程属性", "内容"), ("适合人群", "初学者"), ("核心框架", "PyTorch")]):
        row.cells[0].text, row.cells[1].text = key, value
    for title, body in [("前言：本教程怎么学", "本教程将带你搭建模型。"), ("课程目录", "第 1 章 机器学习……3"),
                        ("学习目标", "独立训练手写数字分类模型。"), ("学习路线", "先阅读章节，再完成实验。")]:
        word.add_heading(title, level=1)
        word.add_paragraph(body)

    def upload(client, headers, base, name):
        raw = BytesIO()
        word.save(raw)
        response = client.post(base + "/documents", headers=headers, files={"file": (name, raw.getvalue())})
        assert response.status_code == 200, response.text
        assert response.json()["data"]["graph_status"] == ("ready" if model_available else "unavailable")

    with TestClient(main.app) as client:
        token = client.post("/api/auth/register", json={"username": "cover-learner", "password": "test-password"})
        headers = {"Authorization": "Bearer " + token.json()["data"]["token"]}
        course = client.post("/api/courses", headers=headers, json={"content": "手写数字识别"})
        base = f"/api/courses/{course.json()['data']['id']}"
        upload(client, headers, base, "课程导读.docx")
        assert client.get(base + "/blocks", headers=headers).json()["data"] == []

        word.add_heading("第 1 章 基础", level=1)
        word.add_heading("1.1 什么是机器学习", level=2)
        text = "机器学习从训练数据中总结规律，并据此预测新样本的类别。"
        word.add_paragraph(text)
        word.add_heading("1.2 模型如何训练", level=2)
        word.add_paragraph("训练过程通过更新参数来降低预测损失。")
        upload(client, headers, base, "完整教程.docx")
        blocks = client.get(base + "/blocks", headers=headers).json()["data"]
        assert [(b["title"], b["status"]) for b in blocks] == [
            ("1.1 什么是机器学习", "current"), ("1.2 模型如何训练", "locked"),
        ]
        assert blocks[0]["question"]["evidence"]["snippet"] == text
        assert [ref["snippet"] for ref in blocks[0]["citations"]] == [text]


def test_chapter_reading_and_checkpoint_use_visible_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "chapter.sqlite3")
    monkeypatch.delenv("LEARNING_MYSQL_URL", raising=False)
    monkeypatch.delenv("LEARNING_RETRIEVAL", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    word = Document()
    word.add_heading("学习目标", level=1)
    word.add_paragraph("理解机器学习、神经网络与深度学习的基本概念及其相互关系。")
    word.add_heading("第 1 章 机器学习与深度学习基础", level=1)
    for title, text in (("1.1 什么是机器学习", "机器学习从数据中总结规律。"),
                        ("1.2 什么是神经网络", "神经网络由神经元按层连接。"),
                        ("1.3 什么是深度学习", "深度学习拥有很多层。"),
                        ("1.4 前向传播与反向传播", "反向传播计算梯度。"),
                        ("1.5 图像分类任务概述", "图像分类输出类别得分。")):
        word.add_heading(title, level=2)
        word.add_paragraph(text)
    word.add_heading("第2章卷积神经网络", level=1)
    word.add_paragraph("卷积层通过卷积核提取图像特征。")
    raw = BytesIO()
    word.save(raw)
    chunks = main.index_chunks("教程.docx", raw.getvalue())
    selected = [index for index, part in enumerate(chunks, 1)
                if part["snippet"] in {"神经网络由神经元按层连接。", "反向传播计算梯度。"}]

    def model(instruction, context, **kwargs):
        if "知识提取" in instruction:
            yield json.dumps({"concepts": [{"id": "intro", "label": "机器学习与深度学习基础",
                                            "aliases": ["机器学习", "深度学习"],
                                            "summary": "基础概念", "sources": selected}]})
        elif "教案设计" in instruction:
            yield json.dumps({"lessons": [{
                "title": "从机器学习到神经网络", "stage": "入门", "minutes": 5, "concepts": ["intro"],
                "objective": "理解基础概念", "hook": "模型如何学习？", "activity": "阅读教程",
                "checkpoint": "解释章名", "exit_ticket": "记录一个要点",
            }]})
        else:
            assert context["sources"] == [{"id": 1, "section": "1.2 什么是神经网络",
                                           "text": "神经网络由神经元按层连接。"}]
            assert "下方原文" in context["question"]
            yield json.dumps({"accuracy": 95, "reasoning": 95, "evidence": 95, "mastered": True,
                              "feedback": "已解释按层连接。", "next_step": "阅读其他层的作用。"})

    monkeypatch.setattr(main, "completion", model)
    with TestClient(main.app) as client:
        token = client.post("/api/auth/register", json={"username": "chapter-learner", "password": "test-password"})
        headers = {"Authorization": "Bearer " + token.json()["data"]["token"]}

        def call(method, url, **kwargs):
            response = client.request(method, "/api" + url, headers=headers, **kwargs)
            assert response.status_code == 200, response.text
            return response.json()["data"]

        cid = call("POST", "/courses", json={"content": "手写数字识别"})["id"]
        base = f"/courses/{cid}"
        doc = call("POST", base + "/documents", files={"file": ("教程.docx", raw.getvalue())})
        assert doc["graph_status"] == "ready"
        blocks = call("GET", base + "/blocks")
        assert len(blocks) == 6
        assert [item["title"].split()[0] for item in blocks[:5]] == ["1.1", "1.2", "1.3", "1.4", "1.5"]
        block = blocks[0]
        path = base + "/blocks/" + block["id"]
        reading = call("GET", path + "/reading")
        assert [section["section"] for section in reading] == ["1.1 什么是机器学习"]
        assert "机器学习从数据中总结规律" in reading[0]["text"]
        assert "神经网络由神经元按层连接" not in reading[0]["text"]
        question = block["question"]
        assert question["level"] == "reading" and question["concept_id"] is None
        assert "机器学习与深度学习基础" not in question["prompt"]
        assert question["evidence"]["snippet"] in reading[0]["text"]


def test_uploaded_material_connects_sources_lessons_and_learner(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "material.sqlite3")
    monkeypatch.delenv("LEARNING_MYSQL_URL", raising=False)
    monkeypatch.delenv("LEARNING_RETRIEVAL", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")

    lesson = {
        "stage": "入门", "minutes": 20, "objective": "解释算法执行步骤",
        "hook": "如何安排一组待排序的卡片？", "activity": "手工排列卡片并画出每轮变化",
        "checkpoint": "随机抽查三组，每组用30秒说明一个场景对应的学习类型及理由，其他组用对照表投票。",
        "exit_ticket": "写出今天容易混淆的一步",
    }
    output = {
        "concepts": [
            {"id": "base", "label": "比较操作", "summary": "判断大小关系", "sources": [1]},
            {"id": "target", "label": "归并排序", "aliases": ["合卡步骤"], "summary": "分解再合并", "sources": [2]},
        ],
        "relations": [
            {"source": "base", "target": "target", "type": "prerequisite", "reason": "合并有序部分需要先理解比较操作", "sources": [1, 2]},
            {"source": "target", "target": "base", "type": "contains"},
        ],
        "lessons": [
            {**lesson, "title": "分解再合并", "concepts": ["target"]},
            {**lesson, "title": "比较元素", "concepts": ["base"]},
        ],
        "advice": [{"concept": "base", "action": "先完成一次比较操作的知识检查"}],
    }

    def model(instruction, context, **kwargs):
        assert [source["id"] for source in context["sources"]] == [1, 2, 3]
        model.calls += 1
        if "课程知识提取" in instruction:
            concepts = output["concepts"] if model.calls > 1 else [{**output["concepts"][0], "sources": [99]}]
            yield json.dumps({"concepts": concepts, "relations": output["relations"]})
        else:
            assert "教案设计" in instruction
            assert [n["id"] for n in context["knowledge"]["concepts"]] == ["base", "target"]
            assert context["learner_evidence"]["scored_count"] == 0
            yield json.dumps({key: output[key] for key in ("lessons", "advice")})

    model.calls = 0
    monkeypatch.setattr(main, "completion", model)
    with TestClient(main.app) as client:
        def login(username):
            registered = client.post("/api/auth/register", json={"username": username, "password": "test-password"})
            return {"Authorization": "Bearer " + registered.json()["data"]["token"]}

        headers = login("learner")
        other = login("different-learner")

        def call(method, path, **kwargs):
            response = client.request(method, "/api" + path, headers=headers, **kwargs)
            assert response.status_code == 200, response.text
            return response.json()["data"]

        cid = call("POST", "/courses", json={"content": "排序"})["id"]
        base = f"/courses/{cid}"
        lesson_text = (
            "归并排序将序列分成更小的部分，对各部分排序后再逐步合并。\n\n"
            + "每一轮合并都要比较两个有序部分的当前元素。" * 55
            + "\n\n章节末尾的边界条件也需要检查。"
        )
        text = f"# 比较操作\n比较操作通过比较两个元素的值来判断它们的顺序。\n# 归并排序\n{lesson_text}"
        doc = call("POST", base + "/documents", files={"file": ("sorting.md", text.encode())})
        assert doc["graph_status"] == "failed"
        assert not call("GET", base + "/material")["knowledge"]["nodes"]
        assert client.get("/api" + base + "/material", headers=other).status_code == 404
        assert call("POST", base + f"/documents/{doc['id']}/graph")["graph_status"] == "ready"
        assert call("POST", base + f"/documents/{doc['id']}/graph")["graph_status"] == "ready"
        assert model.calls == 4
        assert [step["agent"] for step in call("GET", base + "/documents")[0]["agent_trace"]] == [
            "knowledge_extractor", "lesson_designer",
        ]
        assert client.get("/api/agents").json()["data"]["framework"] == "langgraph"
        monkeypatch.delenv("DEEPSEEK_API_KEY")

        material = call("GET", base + "/material")
        targets = {node["label"]: node["id"] for node in material["knowledge"]["nodes"]}
        assert [node["title"] for node in material["plan"]["nodes"]] == ["比较元素", "分解再合并"]
        blocks = call("GET", base + "/blocks")
        assert [block["title"] for block in blocks] == ["比较元素", "分解再合并"]
        assert blocks[0]["origin"] == "lesson" and blocks[0]["citations"][0]["document_id"] == doc["id"]
        assert blocks[1]["concept_ids"] == [targets["归并排序"]] and blocks[1]["status"] == "locked"
        reading_url = base + "/blocks/" + blocks[1]["id"] + "/reading"
        assert client.get("/api" + reading_url, headers=headers).status_code == 409
        assert client.get("/api" + reading_url, headers=other).status_code == 404
        first = blocks[0]
        assert "投票" not in first["checkpoint"] and "比较操作" in first["checkpoint"]
        assert first["question"]["level"] == "diagnostic"
        base_exercise = call("POST", "/exercises/generate", json={
            "content": "比较操作", "course_id": cid, "format": "objective",
        })
        call("POST", f"/exercises/{base_exercise['id']}/answer", json={"content": "1"})
        first = call("GET", base + "/blocks")[0]
        assert first["question"]["level"] == "diagnostic" and first["id"] == blocks[0]["id"]
        first_path = base + "/blocks/" + first["id"]
        assert client.post("/api" + first_path + "/checkpoint", headers=headers, json={
            "content": "依据比较结果判断顺序。", "question_id": "stale-diagnostic-id",
        }).status_code == 409
        saved = call("POST", first_path + "/checkpoint", json={
            "content": "依据比较结果判断顺序。", "question_id": first["question"]["id"],
        })[0]
        for _ in range(5):
            call("POST", f"/exercises/{base_exercise['id']}/answer", json={"content": "0"})
        assert call("GET", base + "/blocks")[0]["question"] == saved["question"]
        target_id = targets["归并排序"]
        assert any(edge["from"] == targets["比较操作"] and edge["to"] == target_id and edge["type"] == "part_of" for edge in material["knowledge"]["edges"])
        profile = call("GET", f"/graphs/profile/{cid}")
        assert next(n for n in profile["nodes"] if n["id"] == target_id)["mastery"] is None
        assert any(node.get("recommendation") for node in profile["nodes"])

        session = call("POST", "/sessions", json={"content": "复习", "course_id": cid})
        contextual = call("POST", f"/sessions/{session['id']}/messages",
                          json={"content": "我该先看哪里？", "block_id": first["id"]})
        assert contextual["block_id"] == first["id"]
        assert contextual["citations"][0]["section"] == "比较操作"
        assert client.post(f"/api/sessions/{session['id']}/messages", headers=headers, json={
            "content": "越级求助", "block_id": blocks[1]["id"],
        }).status_code == 409
        answer = call("POST", f"/sessions/{session['id']}/messages", json={"content": "合卡步骤"})
        assert answer["citations"][0]["document_id"] == doc["id"]
        assert "逐步合并" in answer["citations"][0]["snippet"]

        generated = call("POST", "/learn/explain", json={"course_id": cid, "content": "合卡步骤"})
        assert generated["citations"][0]["document_id"] == doc["id"]
        assert generated["agent_trace"][0]["agent"] == "learner_profiler"
        assert generated["agent_trace"][-1]["agent"] == "content_editor"

        goal = call("POST", "/goals", json={"content": "合卡步骤", "course_id": cid})
        assert [node["label"] for node in goal["nodes"]] == ["比较操作", "归并排序"]
        path = f"/goals/{goal['id']}/path"
        call("PUT", path, json={"confirmed": True})
        invalid = client.put("/api" + path, headers=headers, json={"order": [2, 1]})
        assert invalid.status_code == 422

        exercise = call("POST", "/exercises/generate", json={
            "content": "合卡步骤", "course_id": cid, "format": "objective",
        })
        assert exercise["concept_id"] == target_id
        assert exercise["lesson_id"] == material["plan"]["nodes"][1]["id"]
        call("POST", f"/exercises/{exercise['id']}/answer", json={"content": "0"})
        assert call("GET", path)["nodes"][1]["current"] is None
        def assess(instruction, context, **kwargs):
            if "检查点评估 Agent" in instruction:
                yield json.dumps({"accuracy": 99, "reasoning": 96, "evidence": 98, "mastered": True,
                                  "feedback": "能用比较结果判断顺序。", "next_step": "尝试比较相等的值。"})
            elif "学习画像评估 Agent" in instruction:
                quote = context["student"]
                observations = [] if quote.endswith("？") else [
                    {"candidate": 1, "score": 84, "quote": quote, "feedback": "能说明比较操作的作用。",
                     "next_step": "考虑相同值的情况。"},
                ]
                yield json.dumps({"observations": observations})

        monkeypatch.setattr(main, "agent_model", lambda: assess)
        first_label = "比较操作"
        dialogue_url = f"/sessions/{session['id']}/messages"
        observed = call("POST", dialogue_url, json={"mode": "teach", "content": "比较操作可以判断两元素的大小关系。"})
        assert observed["observations"][0]["score"] == 84
        def first_node():
            return next(n for n in call("GET", f"/graphs/profile/{cid}")["nodes"] if n["label"] == first_label)
        assert first_node()["assessment"]["origin"] == "dialogue"
        score = first_node()["mastery"]
        call("POST", dialogue_url, json={"mode": "teach", "content": "什么是比较操作？"})
        assert first_node()["mastery"] == score
        current = call("POST", first_path + "/checkpoint",
                       json={"content": "依据两个元素的值判断它们的相对顺序，相等时比较结果相同。"})[1]
        assert first_node()["assessment"]["origin"] == "checkpoint"
        assert current["question"]["level"] == "diagnostic"
        assert "归并排序" in current["checkpoint"]
        assert [ref["chunk"] for ref in current["citations"]] == [2]
        assert call("GET", reading_url) == [{
            "document_id": doc["id"], "document": "sorting.md", "section": "归并排序",
            "text": f"# 归并排序\n{lesson_text}", "first_chunk": 2, "last_chunk": 3,
        }]
        with main.db() as c:
            saved = json.loads(c.execute("SELECT body FROM items WHERE kind='learner_graph'").fetchone()["body"])
            assert next(n for n in saved["nodes"] if n["id"] == target_id)["mastery"] is None

        call("DELETE", base + f"/documents/{doc['id']}")
        assert not call("GET", base + "/material")["knowledge"]["nodes"]
        assert target_id not in {node["id"] for node in call("GET", f"/graphs/profile/{cid}")["nodes"]}
        with main.db() as c:
            saved = json.loads(c.execute(
                    "SELECT body FROM items WHERE course=? AND kind='learner_graph'", (cid,),
            ).fetchone()["body"])
            assert target_id not in {node["id"] for node in saved["nodes"]}
