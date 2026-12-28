import json

from fastapi.testclient import TestClient

from app import main


def test_section_checkpoints_and_code_practice_gate_progress_and_quote(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "sections.sqlite3")
    monkeypatch.delenv("LEARNING_MYSQL_URL", raising=False)
    monkeypatch.delenv("LEARNING_RETRIEVAL", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    task = {
        "language": "Python", "skill": "计算序列长度", "prompt": "实现 count_items(values)，返回元素数量。",
        "starter_code": "def count_items(values):\n    pass", "example": {"input": "[3]", "expected": "1"},
        "cases": [{"input": "[]", "expected": "0"}, {"input": "[1, 2]", "expected": "2"}],
    }
    quote = {}
    planner_calls = []

    def model(instruction, context, **kwargs):
        if "课程知识提取" in instruction:
            result = {"concepts": [
                {"id": "list", "label": "列表", "summary": "存储有序元素", "sources": [1]},
                {"id": "length", "label": "序列长度", "summary": "统计元素数量", "sources": [1]},
                {"id": "theory", "label": "训练损失", "summary": "衡量误差", "sources": [2]},
            ]}
        elif "教案设计" in instruction:
            lesson = {"stage": "入门", "minutes": 5, "objective": "读懂原文", "hook": "如何判断？",
                      "activity": "阅读原文", "checkpoint": "解释一项知识", "exit_ticket": "复述要点"}
            result = {"lessons": [{**lesson, "title": "编写代码", "concepts": ["list", "length"]},
                                  {**lesson, "title": "理解指标", "concepts": ["theory"]}]}
        elif "编程实操设计" in instruction:
            planner_calls.append(context["unit"])
            coding = len(planner_calls) == 1
            assert ("训练损失" in json.dumps(context, ensure_ascii=False)) is not coding
            result = {"task": task if coding else None}
        elif "检查点评估 Agent" in instruction:
            result = {"accuracy": 90, "reasoning": 90, "evidence": 90, "mastered": True,
                      "feedback": "解释正确。", "next_step": "核对边界。"}
        elif "静态推演学生的代码" in instruction:
            assert context["cases"] == task["cases"] and "input" not in context
            passed = "return len(values)" in context["code"]
            result = {"prediction": {"status": "output", "result": "预计得到元素总数" if passed else "预计返回固定值",
                                      "explanation": "根据返回语句推演。"},
                      "skill_demonstrated": passed, "cases": ["passed", "passed"],
                      "feedback": "检查是否按列表长度计算。", "next_step": "核对空列表。"}
        elif "预计输出" in instruction:
            result = {"status": "error", "result": "NameError: value", "explanation": "变量未定义。"}
        elif "你是课程助教" in instruction:
            quote.update(context["quoted_code"])
            yield "先检查变量名是否对应形参。"
            return
        else:
            return
        yield json.dumps(result, ensure_ascii=False)

    monkeypatch.setattr(main, "completion", model)
    with TestClient(main.app) as client:
        def register(name):
            token = client.post("/api/auth/register", json={"username": name, "password": "test-password"})
            return {"Authorization": "Bearer " + token.json()["data"]["token"]}

        headers, other = register("practice-owner"), register("practice-other")

        def call(method, path, **kwargs):
            response = client.request(method, path, headers=headers, **kwargs)
            assert response.status_code == 200, response.text
            return response.json()["data"]

        cid = call("POST", "/api/courses", json={"content": "编程课程"})["id"]
        base = f"/api/courses/{cid}"
        material = ("# 列表和序列长度\n列表用于存储有序元素。序列长度表示元素的数量。请编写代码计算它。\n"
                    "# 训练损失\n训练损失用于衡量预测误差。此处只阅读示例代码。")
        call("POST", base + "/documents", files={"file": ("lesson.md", material.encode())})
        first, second = call("GET", base + "/blocks")
        path, next_path = [base + "/blocks/" + item["id"] for item in (first, second)]
        assert first["practice_state"] == "pending"
        assert {question["topic"] for question in first["questions"]} == {"列表", "序列长度"}
        assert "训练损失" not in call("GET", path + "/reading")[0]["text"]
        assert client.post(next_path + "/practice-plan", headers=headers).status_code == 409
        first, _ = call("POST", path + "/practice-plan")
        assert "cases" not in first["practice"]
        call("POST", path + "/practice-plan")
        assert len(planner_calls) == 1

        def revise(block, action, code):
            return call("PUT", path + "/practice-code", json={"task_id": block["practice"]["id"],
                "revision": (block.get("practice_progress") or {}).get("revision", 0), "action": action, "code": code})

        first, _ = revise(first, "simulate", "return value")
        state = first["practice_progress"]
        assert state["analysis"]["status"] == "error" and state["assessment"] is None
        turn = call("POST", path + "/help", json={"mode": "debug", "practice_revision": state["revision"]})
        assert quote["code"] == turn["code_quote"]["code"] == "return value"
        assert turn["code_quote"]["prediction"]["status"] == "error"
        sid = call("POST", "/api/sessions", json={"content": "我的代码", "course_id": cid})["id"]
        cards = f"/api/sessions/{sid}/cards"
        card = call("POST", cards, json={"kind": "code", "block_id": first["id"]})
        call("PUT", cards + f"/{card['id']}/code", json={"revision": 0, "code": "print(1)", "analyze": False})
        turn = call("POST", path + "/help", json={"mode": "debug", "code_card_id": card["id"]})
        assert turn["code_quote"]["code"] == "print(1)"
        assert call("GET", path + "/help")[-1]["code_quote"] == turn["code_quote"]
        assert client.post(path + "/help", headers=other, json={"mode": "debug", "practice_revision": 1}).status_code == 404
        first, _ = revise(first, "submit", "def count_items(values): return 1")
        assert first["practice_progress"]["assessment"]["status"] == "retry"
        assert client.post(path + "/help", headers=headers, json={"mode": "debug", "practice_revision": 1}).status_code == 409
        for question in first["questions"]:
            first, second = call("POST", path + "/checkpoint", json={"content": "解释概念并引用原文。", "question_id": question["id"]})
            assert (first["status"], second["status"]) == ("current", "locked")
        first, second = revise(first, "submit", "def count_items(values): return len(values)")
        assert (first["status"], second["status"]) == ("done", "current")
        assert first["practice_progress"]["assessment"]["status"] == "passed"
        assert call("GET", base + "/blocks")[0]["practice_progress"] == first["practice_progress"]
        assert client.post(next_path + "/help", headers=headers,
                           json={"mode": "debug", "code_card_id": card["id"]}).status_code == 404
        assert "序列长度" not in call("GET", next_path + "/reading")[0]["text"]
        _, second = call("POST", next_path + "/practice-plan")
        assert second["practice_state"] == "none" and "practice" not in second
