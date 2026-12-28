import json

from fastapi.testclient import TestClient

from app import main


def test_reinforcement_feedback_card_quotes_and_card_deletion(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "feedback.sqlite3")
    for name in ("DEEPSEEK_API_KEY", "LEARNING_MYSQL_URL", "LEARNING_RETRIEVAL", "LEARNING_DEBUG_UNLOCK"):
        monkeypatch.delenv(name, raising=False)
    prompts = ["计数从 2 开始增加 3 次后总量是多少？说明每步怎样增加。",
               "计数从 4 开始增加 2 次后总量是多少？写出中间过程。"]
    drafted = []
    rubric = ["写出逐次增加的过程", "准确计算最终总量"]

    def model(instruction, context, **kwargs):
        if "本节巩固练习智能体" in instruction:
            drafted.append(context)
            yield json.dumps({"slot": 1, "prompt": prompts[len(drafted) - 1],
                              "evidence_quote": "计数从 1 开始逐次增加",
                              "rubric": rubric, "reason": "检查逐次增加过程是否理解。"})
        elif "审核这道巩固题" in instruction:
            yield json.dumps({"answerable": True, "aligned": True, "no_answer_leak": True})
        elif "个人检查点评估" in instruction:
            assert context["rubric"] == rubric
            correct = context["answer"] == "2、3、4、5"
            yield json.dumps({"accuracy": 95 if correct else 30, "reasoning": 95 if correct else 40,
                              "evidence": 95 if correct else 40, "mastered": correct,
                              "feedback": "过程和总量一致。" if correct else "需要逐次列出增加后的总量。",
                              "next_step": "核对增加次数。"})
        elif "学习对话路由" in instruction:
            yield json.dumps({"mode": "rag", "role": "peer"})
        elif "你是课程助教" in instruction:
            yield "先核对每一步增加前后的值 [1]。"
        elif "学习画像评估" in instruction:
            yield json.dumps({"observations": []})

    with TestClient(main.app) as client:
        def login(name):
            token = client.post("/api/auth/register", json={"username": name, "password": "test-password"})
            return {"Authorization": "Bearer " + token.json()["data"]["token"]}

        owner, other = login("feedback-owner"), login("feedback-other")

        def call(method, path, **kwargs):
            response = client.request(method, path, headers=owner, **kwargs)
            assert response.status_code == 200, response.text
            return response.json()["data"]

        cid = call("POST", "/api/courses", json={"content": "计数"})["id"]
        base = f"/api/courses/{cid}"
        text = "# 计数\n计数从 1 开始逐次增加，增加一次，数量就比之前多一。\n# 比较\n比较用于判断两个数字谁更大。"
        call("POST", base + "/documents", files={"file": ("count.md", text.encode())})
        first, second = call("GET", base + "/blocks")
        path = base + "/blocks/" + first["id"]
        sid = call("POST", "/api/sessions", json={"content": "练习", "course_id": cid})["id"]
        another = call("POST", "/api/sessions", json={"content": "其他", "course_id": cid})["id"]
        cards_url = f"/api/sessions/{sid}/cards"
        monkeypatch.setattr(main, "agent_model", lambda: model)
        assert client.post(cards_url + "/reinforcement", headers=other, json={"block_id": first["id"]}).status_code == 404
        assert client.post(cards_url + "/reinforcement", headers=owner, json={"block_id": second["id"]}).status_code == 409
        card = call("POST", cards_url + "/reinforcement", json={"block_id": first["id"]})
        assert "rubric" not in card["exercise"] and "refs" not in card["exercise"]
        eid = card["exercise"]["id"]
        answer_url = f"/api/exercises/{eid}/answer"
        failed = call("POST", answer_url, json={"content": "5"})
        assert failed["assessment"]["status"] == "retry"
        passed = call("POST", answer_url, json={"content": "2、3、4、5"})
        assert passed["assessment"]["status"] == "passed" and passed["grading"] == "formative"
        assert call("GET", base + "/blocks")[1]["status"] == "locked"
        history = call("GET", path + "/feedback")
        assert [row["assessment"]["status"] for row in history] == ["passed", "retry"]
        assert "rubric" not in json.dumps(history)
        quote = call("POST", path + "/help", json={"card": f"stored:{card['id']}", "question": "这一题哪里需要注意？"})
        assert quote["card_quote"]["content"] == prompts[0]
        assert quote["card_quote"]["feedback"] == passed["feedback"]
        assert client.delete(f"/api/sessions/{another}/cards/{card['id']}", headers=owner).status_code == 404
        assert client.delete(cards_url + f"/{card['id']}", headers=other).status_code == 404
        call("DELETE", cards_url + f"/{card['id']}")
        assert call("GET", cards_url) == []
        assert len(call("GET", path + "/feedback")) == 2
        assert call("GET", path + "/help")[-1]["card_quote"]["content"] == prompts[0]
        assert client.post(path + "/help", headers=owner, json={"card": f"stored:{card['id']}", "question": "再看一下？"}).status_code == 404
        again = call("POST", cards_url + "/reinforcement", json={"block_id": first["id"]})
        assert drafted[-1]["previous_tasks"] == [prompts[0]]
        note = call("POST", cards_url, json={"kind": "note", "content": "需要核对增加次数", "block_id": first["id"]})
        code = call("POST", cards_url, json={"kind": "code", "block_id": first["id"]})
        for item in (note, code, again):
            call("DELETE", cards_url + f"/{item['id']}")
        assert call("GET", cards_url) == []
