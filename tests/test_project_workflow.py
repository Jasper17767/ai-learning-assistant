import json

from app import main
from app.project_workflow import build_blueprint, inspect_structure, report_valid
from test_guided_learning import project, tutor, post_turn


def reviewer(mode="passed", seen=None):
    def model(instruction, context, **kwargs):
        if seen is not None:
            seen.append((instruction, context))
        if "项目代码独立验收器" in instruction:
            findings = []
            for item in context["requirements"]:
                task = next((t for t in context["project_plan"]["tasks"] if t["id"] == item["task_id"]), {"path":"main.py"})
                path = task["path"] if task["path"] in context["files"] else next(iter(context["files"]))
                quote = context["files"][path]
                findings.append({"requirement": item["index"], "status": mode if mode in {"failed", "uncertain"} else "passed",
                    "reason": "实现输入变换并返回处理后的结果，符合当前任务约定。", "path": path,
                    "symbol": "forward", "quote": "forged code quote" if mode == "forged" else quote})
            if mode == "incomplete":
                findings.pop()
            yield json.dumps({"findings": findings, "feedback": "已核对任务要求与实际代码。",
                              "next_question": "请解释这段实现如何把输入变为输出，并说明修改参数后会发生什么。"})
        else:
            yield from tutor()(instruction, context, **kwargs)
    return model


def advance(project, monkeypatch):
    _, _, _, call, _, sid, state, _ = project
    monkeypatch.setattr(main, "agent_model", lambda: reviewer())
    state = post_turn(call, sid, state, "分类输出样本类别，需要独立数据评价。", "prepare-theory1")
    state = post_turn(call, sid, state, "训练集不能代替独立评价，避免高估泛化。", "prepare-theory2")
    state = call("POST", f"/sessions/{sid}/sections/activate", json={"section_id": "lesson:2", "version": state["version"]})
    return call, sid, state


def check(call, sid, state, key="check-task-001", whole=False):
    path = f"/sessions/{sid}/project-review" if whole else f"/sessions/{sid}/tasks/{state['current_task']['id']}/review"
    return call("POST", path, json={"request_id": key, "version": state["version"], "workspace_version": state["workspace_version"]})


def test_plan_actions_create_file_and_preserve_binding_after_rename(project, monkeypatch):
    call, sid, state = advance(project, monkeypatch)
    assert state["blueprint"]["tasks"] and state["current_task"]
    task = state["current_task"]
    create = next(a for a in state["task_actions"] if a["kind"] == "create_file")
    response = call("POST", f"/sessions/{sid}/workspace-actions/execute", json={"action_id": create["id"], "workspace_version": state["workspace_version"]})
    state, fid = response["state"], response["file_id"]
    state = call("PUT", f"/sessions/{sid}/files/{fid}", json={"path": "equivalent.py", "content": "def forward(x):\n    return x * 2\n", "revision": 1})
    reopened = call("POST", f"/sessions/{sid}/workspace-actions/execute", json={"action_id": create["id"], "workspace_version": state["workspace_version"]})
    assert reopened["file_id"] == fid and reopened["path"] == "equivalent.py"
    assert len(reopened["state"]["files"]) == 1
    assert reopened["state"]["current_task"]["id"] == task["id"]
    assert reopened["state"]["files"][0]["content"].endswith("return x * 2\n")


def test_submit_code_without_chat_returns_feedback_and_does_not_fake_understanding(project, monkeypatch):
    call, sid, state = advance(project, monkeypatch)
    seen = []
    monkeypatch.setattr(main, "agent_model", lambda: reviewer(seen=seen))
    state = call("POST", f"/sessions/{sid}/files", json={"path": "main.py", "content": "def forward(x):\n    return x * 2\n"})
    state = check(call, sid, state)
    assert state["turns"][-1]["kind"] == "task_review"
    assert state["turns"][-1]["student_text"] == ""
    assert "快照" in state["turns"][-1]["reply"]["content"]
    assert state["current_task"]["status"] == "awaiting_explanation"
    assert not state["sections"][1]["requirements"]["project_tasks"]
    assert all(e["source"] == "code" for e in state["evidence"] if e.get("task_id"))
    before = (len(state["reviews"]), len(state["evidence"]), state["version"])
    same = check(call, sid, state)
    assert (len(same["reviews"]), len(same["evidence"]), same["version"]) == before
    context = next(c for i, c in seen if "项目代码独立验收器" in i)
    assert context["files"]["main.py"].endswith("return x * 2\n")
    assert context["changes"][0]["kind"] == "added"
    state = post_turn(call, sid, state, "每个输入值都乘以二并返回，改变系数就改变输出的缩放。", "explain-code1")
    state = post_turn(call, sid, state, "新的输入会执行同样的缩放，不能硬编码固定样本的输出。", "explain-code2")
    assert state["tasks"][0]["status"] == "passed"
    assert state["sections"][1]["status"] == "done"
    assert not state["project_status"]["code_complete"]
    state = check(call, sid, state, "project-final-001", whole=True)
    assert state["project_status"]["code_complete"]
    assert state["project_status"]["runtime"] == "not_verified"
    file = state["files"][0]
    state = call("PUT", f"/sessions/{sid}/files/{file['id']}", json={"path": file["path"], "content": "def forward(x):\n    pass\n", "revision": file["revision"]})
    assert not state["project_status"]["code_complete"]
    assert state["tasks"][0]["status"] == "needs_review"
    assert state["sections"][1]["status"] == "done" and state["sections"][1]["needs_review"]


def test_static_errors_placeholders_and_invalid_model_reviews_cannot_pass(project, monkeypatch):
    call, sid, state = advance(project, monkeypatch)
    state = call("POST", f"/sessions/{sid}/files", json={"path": "main.py", "content": "def forward(x):\n    pass\n"})
    state = check(call, sid, state, "empty-impl-review")
    assert state["reviews"][-1]["status"] == "needs_changes"
    assert state["reviews"][-1]["findings"][0]["kind"] == "placeholder"
    file = state["files"][0]
    state = call("PUT", f"/sessions/{sid}/files/{file['id']}", json={"path": file["path"], "content": "def forward(x):\n    return x * 2\n", "revision": file["revision"]})
    for index, mode in enumerate(("forged", "incomplete", "failed", "uncertain")):
        monkeypatch.setattr(main, "agent_model", lambda mode=mode: reviewer(mode))
        state = check(call, sid, state, f"invalid-review-{index}")
        assert not state["tasks"][0]["implementation_current"]
        assert not state["project_status"]["code_complete"]
        assert state["reviews"][-1]["status"] == ("unavailable" if mode in {"forged", "incomplete"} else "needs_changes")


def test_review_model_outage_retry_and_permission_isolation(project, monkeypatch):
    client, headers, other, _, _, _, _, _ = project
    call, sid, state = advance(project, monkeypatch)
    state = call("POST", f"/sessions/{sid}/files", json={"path": "main.py", "content": "def forward(x):\n    return x * 2\n"})
    monkeypatch.setattr(main, "agent_model", lambda: None)
    state = check(call, sid, state, "offline-task-review")
    assert state["turns"][-1]["status"] == "pending" and not state["evidence"][-1].get("review_id")
    assert not state["tasks"][0]["implementation_current"]
    task_id = state["current_task"]["id"]
    payload = {"request_id": "offline-task-review", "version": state["version"], "workspace_version": state["workspace_version"]}
    assert client.post(f"/api/sessions/{sid}/tasks/{task_id}/review", headers=other, json=payload).status_code == 404
    monkeypatch.setattr(main, "agent_model", lambda: reviewer())
    state = check(call, sid, state, "offline-task-review")
    assert state["turns"][-1]["status"] == "done" and state["tasks"][0]["implementation_current"]
    assert client.post(f"/api/sessions/{sid}/workspace-actions/execute", headers=headers,
        json={"action_id": "invented", "workspace_version": state["workspace_version"]}).status_code == 404


def test_select_code_uses_server_snapshot_and_reports_modified_work(project, monkeypatch):
    client, headers, _, _, _, _, _, _ = project
    call, sid, state = advance(project, monkeypatch)
    seen = []
    monkeypatch.setattr(main, "agent_model", lambda: reviewer(seen=seen))
    code = "def forward(x):\n    return x * 2\n"
    state = call("POST", f"/sessions/{sid}/files", json={"path": "main.py", "content": code})
    file = state["files"][0]
    payload = {"request_id": "selection-msg-01", "content": "我理解这里把输入乘以二再返回。", "version": state["version"],
        "workspace_version": state["workspace_version"], "task_id": state["current_task"]["id"],
        "selection": {"file_id": file["id"], "revision": file["revision"], "start": 4, "end": 11}}
    state = call("POST", f"/sessions/{sid}/guided/messages", json=payload)
    teaching = next(c for i, c in seen if "项目式引导学习导师" in i)
    assert teaching["workspace"]["selection"]["text"] == code[4:11]
    assert teaching["workspace"]["current_task"]["id"]
    assert teaching["allowed_workspace_actions"]
    invalid = {**payload, "request_id": "bad-selection-02", "version": state["version"], "selection": {"file_id": file["id"], "revision": 99, "start": 0, "end": 3}}
    assert client.post(f"/api/sessions/{sid}/guided/messages", headers=headers, json=invalid).status_code == 409


def test_changes_during_review_do_not_commit_or_unlock(project, monkeypatch):
    client, headers, _, _, _, _, _, _ = project
    call, sid, state = advance(project, monkeypatch)
    state = call("POST", f"/sessions/{sid}/files", json={"path": "main.py", "content": "def forward(x):\n    return x * 2\n"})
    file = state["files"][0]
    def model(instruction, context, **kwargs):
        if "项目代码独立验收器" in instruction:
            call("PUT", f"/sessions/{sid}/files/{file['id']}", json={"path": file["path"], "content": "def forward(x):\n    pass\n", "revision": 1})
        yield from reviewer()(instruction, context, **kwargs)
    monkeypatch.setattr(main, "agent_model", lambda: model)
    response = client.post(f"/api/sessions/{sid}/tasks/{state['current_task']['id']}/review", headers=headers,
        json={"request_id": "review-conflict-01", "version": state["version"], "workspace_version": state["workspace_version"]})
    assert response.status_code == 409
    state = call("GET", f"/sessions/{sid}/learning-state")
    assert state["reviews"] == [] and not state["project_status"]["code_complete"]
    assert state["pending"] is None and state["turns"][-1]["status"] == "pending"


def test_fallback_plan_follows_current_sections_and_old_sessions_can_upgrade(project, monkeypatch):
    _, _, _, call, _, _, _, create = project
    sid, state = create("使用CNN完成手写数字识别项目")
    programming = [section for section in state["sections"] if section["programming"]]
    assert len(state["tasks"]) == len(programming)
    assert {task["section_id"] for task in state["tasks"]} == {section["id"] for section in programming}
    assert {task["path"] for task in state["tasks"]} == {"main.py"}
    assert not state["project_status"]["code_complete"]
    call("POST", f"/sessions/{sid}/files", json={"path": "existing.py", "content": "print(1)"})
    with main.db() as c:
        uid = c.execute("SELECT id FROM users WHERE name=?", ("project-student",)).fetchone()["id"]
        cid = main.get(c, uid, "session", sid)[1]
        run = next(r for r in main.items(c, uid, "learning_run", cid) if r["session_id"] == sid)
        run.pop("blueprint", None)
        main.update_body(c, uid, run["id"], {k:v for k,v in run.items() if k not in {"id", "created"}})
    state = call("GET", f"/sessions/{sid}/learning-state")
    assert not state["tasks"]
    state = call("POST", f"/sessions/{sid}/project-plan", json={"version": state["version"]})
    assert state["tasks"] and state["files"][0]["content"] == "print(1)"


def test_local_import_contracts_and_snapshot_validity():
    files = [{"id":1,"path":"model.py","content":"def forward(x):\n    return x * 2\n"},
             {"id":2,"path":"main.py","content":"from model import Missing\n"}]
    issues = inspect_structure(files)["issues"]
    assert issues and "Missing" in issues[0]["reason"]
    report = {"kind":"task_review", "covered_files":{"1":{"path":"model.py","hash":"wrong"}}}
    assert not report_valid(report, files)


def test_rechecked_new_code_requires_explanation_for_that_version(project, monkeypatch):
    call, sid, state = advance(project, monkeypatch)
    state = call("POST", f"/sessions/{sid}/files", json={"path":"main.py", "content":"def forward(x):\n    return x * 2\n"})
    state = check(call, sid, state, "explain-version-check1")
    explanation = "输入乘以二返回，改变参数会改变缩放结果。"
    state = post_turn(call, sid, state, explanation, "explain-version-msg1")
    assert state["tasks"][0]["status"] == "passed"
    file = state["files"][0]
    state = call("PUT", f"/sessions/{sid}/files/{file['id']}", json={"path":file["path"],"content":"def forward(x):\n    return x * 3\n", "revision":file["revision"]})
    state = check(call, sid, state, "explain-version-check2")
    assert state["tasks"][0]["status"] == "awaiting_explanation"
    assert not state["tasks"][0]["explained"]


def test_unrelated_file_keeps_task_report_but_invalidates_full_project_review(project, monkeypatch):
    call, sid, state = advance(project, monkeypatch)
    state = call("POST", f"/sessions/{sid}/files", json={"path":"main.py","content":"def forward(x):\n    return x * 2\n"})
    state = check(call, sid, state, "scope-task-review1")
    assert state["tasks"][0]["implementation_current"]
    state = check(call, sid, state, "scope-final-review1", whole=True)
    assert state["project_status"]["code_complete"]
    state = call("POST", f"/sessions/{sid}/files", json={"path":"notes.py","content":"note = 'independent'\n"})
    assert state["tasks"][0]["implementation_current"]
    assert not state["project_status"]["code_complete"]


def test_explicit_coding_goal_creates_project_even_when_source_lessons_are_theoretical():
    section = {"id":"theory", "title":"卷积原理", "objective":"解释局部特征", "programming":False,
               "concept_ids":["cnn"], "sources":[]}
    run = {"goal":"学习CNN并完成手写数字识别代码", "sections":[section]}
    plan = build_blueprint(None, run, 1)
    assert len(plan["tasks"]) == 1 and plan["tasks"][0]["path"] == "main.py"
    assert plan["tasks"][0]["objective"] == section["objective"]
    assert build_blueprint(None, {**run, "goal":"理解卷积的数学定义"}, 1) is None
