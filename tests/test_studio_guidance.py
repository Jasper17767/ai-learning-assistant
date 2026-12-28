import json

from fastapi.testclient import TestClient

from app import main


def test_agents_publish_audited_questions_cards_and_per_card_modes(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DB", tmp_path / "studio.sqlite3")
    for name in ("LEARNING_MYSQL_URL", "LEARNING_RETRIEVAL", "LEARNING_DEBUG_UNLOCK", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    calls, routes = [], []
    rubric = ["区别按规则匹配和通过样本归纳", "说明写法变化为何难以枚举"]

    def model(instruction, context, **kwargs):
        if "教学调度与内容起草" in instruction:
            calls.append(context)
            assert "cognitive_state" in context["learner"] and "behavior" in context["learner"]
            if context["slots"] and not context["existing_cards"]:
                result = {
                    "cards": [{"kind": "compare", "title": "规则与样本怎样区分",
                               "reason": "先检查两个方法的使用条件。", "content": "不同写法让固定规则难以枚举，比较两种方法时先检查规则和样本的来源 [1]。",
                               "opener": "遇到新写法时，规则从哪里来？"},
                              {"kind": "plan", "title": "与本节不相关的计划", "reason": "无关内容夹在草稿中。",
                               "content": "这是一张有编号但不能帮助学生完成本节目标的卡片 [1]。",
                               "opener": "这张卡片应在审核时被拒绝。"}],
                    "questions": [{"slot": 1, "kind": "compare",
                                   "prompt": "如果数字 7 多了一道横杠，为什么固定规则更难覆盖？训练方法怎样处理这类变化？",
                                   "evidence_quote": "手写数字 7 的笔画经常变化", "rubric": rubric},
                                  {"slot": 99, "kind": "apply", "prompt": "请根据教材判断这一情况能否使用分类规则？",
                                   "evidence_quote": "手写数字 7 的笔画", "rubric": rubric}],
                }
            else:
                result = {"cards": [], "questions": []}
        elif "模拟与教研审核" in instruction:
            result = {"reject_cards": [2], "reject_slots": []}
        elif "学习对话路由" in instruction:
            routes.append(context)
            mode = {"我来讲给你听": "teach", "如果规则漏掉一种写法怎么办？": "socratic",
                    "课外拓展呢？": "open"}.get(context["question"], "rag")
            result = {"mode": mode, "role": "tutee" if mode == "teach" else "peer"}
        elif "个人检查点评估" in instruction:
            assert context["rubric"] == rubric
            assert context["sources"][0]["text"].startswith("# 规则与样本")
            result = {"accuracy": 95, "reasoning": 95, "evidence": 95, "mastered": True,
                      "feedback": "说明了新写法与训练样本的关系。", "next_step": "再比较其他字形。"}
        elif "开放知识" in instruction or "课外拓展" in instruction:
            yield "还可以研究不同人群的手写样本分布。"
            return
        elif "只问一个问题" in instruction:
            yield "你会选哪一种写法来检验规则的边界？"
            return
        elif "学徒" in instruction:
            yield "如果换一个人的写法，你会先核对什么？"
            return
        elif "你是课程助教" in instruction:
            yield "对照两种方法使用的信息来源 [1]。"
            return
        elif "学习画像评估" in instruction:
            result = {"observations": []}
        else:
            return
        yield json.dumps(result, ensure_ascii=False)

    with TestClient(main.app) as client:
        def register(name):
            response = client.post("/api/auth/register", json={"username": name, "password": "test-password"})
            return {"Authorization": "Bearer " + response.json()["data"]["token"]}

        headers, other = register("studio-learner"), register("studio-other")

        def call(method, path, **kwargs):
            response = client.request(method, path, headers=headers, **kwargs)
            assert response.status_code == 200, response.text
            return response.json()["data"]

        cid = call("POST", "/api/courses", json={"content": "机器学习"})["id"]
        base = f"/api/courses/{cid}"
        text = "# 规则与样本\n手写数字 7 的笔画经常变化，固定规则难以枚举各种写法。机器学习可从带标签的样本归纳规律。"
        call("POST", base + "/documents", files={"file": ("lesson.md", text.encode())})
        monkeypatch.setattr(main, "agent_model", lambda: model)
        before, = call("GET", base + "/blocks")
        path = base + "/blocks/" + before["id"]
        assert client.post(path + "/guidance", headers=other).status_code == 404
        after, = call("POST", path + "/guidance")
        guide, = after["learning_cards"]
        question, = after["questions"]
        assert guide["kind"] == "compare" and guide["citations"][0]["section"] == "规则与样本"
        assert question["task_type"] == "compare" and "横杠" in question["prompt"]
        assert "rubric" not in question and question["id"] != before["question"]["id"]
        assert call("POST", path + "/guidance")[0]["learning_cards"] == [guide] and len(calls) == 1
        assert client.post(path + "/help", headers=headers,
                           json={"card": "guide:missing", "question": "这是什么？"}).status_code == 404
        card = "guide:" + guide["id"]
        for content, expected in [("这两个方式怎样区分？", "rag"), ("我来讲给你听", "teach"),
                                  ("如果规则漏掉一种写法怎么办？", "socratic"), ("课外拓展呢？", "open")]:
            turn = call("POST", path + "/help", json={"card": card, "question": content})
            assert turn["mode"] == expected and turn["card"] == card
        assert turn["citations"] == [] and turn["content"].startswith("课外拓展（未由课程资料核验）")
        assert routes[1]["recent_turns"][0]["mode"] == "rag"
        call("POST", path + "/help", json={"card": "question:" + question["discussion_id"], "question": "如何判断？"})
        assert routes[-1]["card_kind"] == "checkpoint" and routes[-1]["recent_turns"] == []
        rest = call("GET", path + "/help")
        assert len(rest) == 5 and rest[-1]["card"] == "question:" + question["discussion_id"]
        graded, = call("POST", path + "/checkpoint", json={"question_id": question["id"], "content": "固定规则需要枚举写法。训练方法从带标签样本归纳。"})
        assert graded["status"] == "done"
        assert graded["questions"][0]["id"] == question["id"]
        call("POST", path + "/guidance")
        assert len(calls) == 2 and calls[-1]["signals"]["recent_feedback"][0]["status"] == "passed"
