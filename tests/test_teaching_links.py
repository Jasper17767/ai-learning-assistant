import json

from fastapi.testclient import TestClient

from app import main


def test_related_instruction_and_verified_transfer_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "links.sqlite3")
    for name in ("LEARNING_MYSQL_URL", "LEARNING_RETRIEVAL", "LEARNING_DEBUG_UNLOCK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only")
    labels = ["比较操作", "递归", "归并排序"]
    concepts = [{"id": key, "label": label, "summary": label, "sources": [i]}
                for i, (key, label) in enumerate(zip("abc", labels), 1)]
    lesson = {"stage": "基础", "minutes": 5, "objective": "理解算法", "hook": "如何排序？",
              "activity": "阅读原文", "checkpoint": "解释算法", "exit_ticket": "记录疑问"}
    bridges, verified = [], []

    def model(instruction, context, **kwargs):
        if "课程知识提取" in instruction:
            result = {"concepts": concepts, "relations": [
                {"source": "a", "target": "c", "type": "prerequisite", "reason": "合并有序列表需要比较队首", "sources": [1, 3]},
                {"source": "b", "target": "c", "type": "related"},
            ]}
        elif "教案设计" in instruction:
            result = {"lessons": [{**lesson, "title": label, "concepts": [key]} for key, label in zip("abc", labels)]}
        elif "教学调度与内容起草" in instruction:
            bridges.append(context["bridges"])
            assert context["bridges"]
            link = context["bridges"][0]
            left, right = link["sources"]
            cards = [{"kind": "explain", "title": "合并之前先比较",
                      "reason": "复习以前容易遗漏的比较步骤。",
                      "content": f"比较操作用来判断两个数大小 [{left}]，归并排序合并时要比较队首元素 [{right}]。",
                      "opener": "考虑两个有序列表的首元素。"}]
            questions = [{"slot": i, "kind": "apply",
                          "prompt": "归并排序合并 [3,8] 和 [4,5] 时，哪一步要用到比较操作？写出前两次选择及理由。",
                          "evidence_quote": "比较操作通过比较两个数来判断大小",
                          "rubric": ["准确指出比较两个队首的时机", "正确说明两次取出元素的理由"]}
                         for i, q in enumerate(context["slots"], 1) if q["topic"] == "比较操作"]
            result = {"cards": cards, "questions": questions}
        elif "模拟与教研审核" in instruction:
            result = {"reject_cards": [], "reject_slots": []}
        elif "个人检查点评估" in instruction:
            answer = context["answer"]
            linked = "前两次" in context["question"]
            if linked:
                assert len(context["sources"]) == 2 and context["rubric"]
            score = 76 if answer == "弱但通过" else 95
            result = {"accuracy": score, "reasoning": score, "evidence": score, "mastered": True,
                      "feedback": "继续梳理具体步骤。", "next_step": "比较两个队首。"}
        elif "学习画像评估" in instruction:
            student = context["student"]
            index = next((c["index"] for c in context["candidates"] if c["topic"] == "递归"), None)
            result = {"observations": [{"candidate": index, "score": 20, "quote": student,
                                         "feedback": "混淆了每次拆分与终止条件。",
                                         "next_step": "检查规模为一时如何结束。"}]
                      if index and ("无限" in student or "终止条件是什么" in student) else []}
        elif "跨知识点证据复核" in instruction:
            verified.append(context)
            result = {"confirmed": "我认为" in context["student"]}
        elif "学习对话路由" in instruction:
            result = {"mode": "rag", "role": "peer"}
        elif "你是课程助教" in instruction:
            yield "先核对终止条件 [1]。"
            return
        else:
            return
        yield json.dumps(result, ensure_ascii=False)

    monkeypatch.setattr(main, "completion", model)
    with TestClient(main.app) as client:
        login = client.post("/api/auth/register", json={"username": "linked-student", "password": "test-password"})
        headers = {"Authorization": "Bearer " + login.json()["data"]["token"]}

        def call(method, path, **kwargs):
            response = client.request(method, "/api" + path, headers=headers, **kwargs)
            assert response.status_code == 200, response.text
            return response.json()["data"]

        cid = call("POST", "/courses", json={"content": "排序"})["id"]
        root = f"/courses/{cid}"
        material = ("# 比较操作\n比较操作通过比较两个数来判断大小。\n"
                    "# 递归\n递归需要缩小问题规模，规模为一时结束。\n"
                    "# 归并排序\n归并排序要合并有序列表，合并时比较两个队首。")
        doc = call("POST", root + "/documents", files={"file": ("sort.md", material.encode())})
        assert doc["graph_status"] == "ready"
        first, second, third = call("GET", root + "/blocks")
        path = root + "/blocks/" + third["id"]
        for block, answer in [(first, "弱但通过"), (second, "递归的规模会缩小")]:
            call("POST", root + "/blocks/" + block["id"] + "/checkpoint", json={"content": answer})

        result = call("POST", path + "/guidance")[2]
        assert bridges[0][0]["topic"] == "比较操作"
        assert bridges[0][0]["mastery"] == 76 and bridges[0][0]["checkpoint_passed"] is True
        assert result["learning_cards"][0]["bridge_keys"]
        review, = [q for q in result["questions"] if q.get("related_to")]
        assert review["topic"] == "比较操作" and review["current_evidence"]["section"] == "归并排序"
        reading, = call("GET", path + "/reading")
        assert reading["section"] == "归并排序" and "判断大小" not in reading["text"]
        call("POST", path + "/checkpoint", json={"question_id": review["id"], "content": "先选 3，再比较 8 与 4 后选 4。"})
        def profile():
            return {n["label"]: n for n in call("GET", f"/graphs/profile/{cid}")["nodes"]}
        assert profile()["比较操作"]["mastery"] > 76
        assert profile()["比较操作"]["assessment"]["origin"] == "checkpoint"

        turn = call("POST", path + "/help", json={"question": "终止条件是什么？"})
        assert turn["related_observations"] == [] and profile()["递归"]["mastery"] == 95
        turn = call("POST", path + "/help", json={"question": "我认为这一步可以无限拆分，根本不必结束。"})
        assert [item["topic"] for item in turn["related_observations"]] == ["递归"]
        assert verified[-1]["relationship"] == ["归并排序", "相关"] or verified[-1]["relationship"] == ("归并排序", "相关")
        state = profile()["递归"]
        assert state["mastery"] < 95 and state["assessment"]["quote"].startswith("我认为")
        assert state["checkpoint_passed"] is True
        refreshed = call("POST", path + "/guidance")[2]
        assert any(q.get("related_to") and q["topic"] == "递归" for q in refreshed["questions"])
