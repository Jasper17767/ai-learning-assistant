"""Session project API. Uses the existing authenticated SQLite/MySQL repository."""
import json
import time
from typing import Literal
from fastapi import Depends
from pydantic import BaseModel, Field
from .model import reply_metrics
from .dialogue_branch import classify as classify_mainline, answer as answer_branch

from .agents import ask, Output
from .course_material import course_material, normalized
from .guided_learning import (assess, fingerprint, make_sections, predict_project,
                              progress, teach, validate_path)
from .project_workflow import (actions_for, build_blueprint, covered_files, gate_sections, inspect_structure,
    file_fingerprints, report_valid, review_implementation, symbol_ranges, task_states, workspace_context)


class NewProject(BaseModel):
    course_id: int
    content: str = Field(min_length=1, max_length=100)
    goal: str = Field(min_length=1, max_length=1200)
    document_ids: list[int] = Field(default_factory=list, max_length=100)


class FileInput(BaseModel):
    path: str = Field(min_length=1, max_length=180)
    content: str = Field(default="", max_length=120000)
    revision: int = Field(default=0, ge=0)


class SelectionInput(BaseModel):
    file_id: int
    revision: int = Field(ge=1)
    start: int = Field(ge=0)
    end: int = Field(ge=1)


class TurnInput(BaseModel):
    request_id: str = Field(min_length=8, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    content: str = Field(default="", max_length=8000)
    version: int = Field(ge=1)
    workspace_version: int = Field(ge=0)
    simulation_id: int | None = None
    task_id: str | None = None
    kind: Literal["message", "task_review", "project_review"] = "message"
    selection: SelectionInput | None = None


class ActionInput(BaseModel):
    action_id: str
    workspace_version: int = Field(ge=0)


class TaskActivation(BaseModel):
    version: int = Field(ge=1)


class Revision(BaseModel):
    revision: int = Field(ge=1)


class SimulateInput(BaseModel):
    request_id: str = Field(min_length=8, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    entry: str = Field(min_length=1, max_length=180)
    inputs: str = Field(default="", max_length=5000)
    workspace_version: int = Field(ge=0)


class ActivateInput(BaseModel):
    section_id: str
    version: int = Field(ge=1)


class PriorMatches(Output):
    indices: list[int] = Field(max_length=30)


def install_guided_api(app, repo):
    """Access repository functions dynamically, including tests' isolated DB/model."""
    auth = repo["user"]

    def fail(code, message):
        repo["fail"](code, message)

    def rows(c, u, kind, cid, sid=None):
        values = repo["items"](c, u, kind, cid)
        return [x for x in values if sid is None or x.get("session_id") == sid]

    def save(c, u, item):
        repo["update_body"](c, u, item["id"], {k: v for k, v in item.items() if k not in {"id", "created"}})

    def load(c, u, sid, lock=False):
        session, cid = repo["get"](c, u, "session", sid)
        if lock:
            repo["lock_course"](c, u, cid)
        values = rows(c, u, "learning_run", cid, sid)
        if not values:
            fail(404, "此会话尚未创建引导学习实例")
        return values[0], cid

    def evidence(c, u, cid, sid):
        return rows(c, u, "learning_evidence", cid, sid)

    def files(c, u, cid, sid):
        return rows(c, u, "workspace_file", cid, sid)

    def file_map(c, u, cid, sid):
        return {f["path"]: f["content"] for f in files(c, u, cid, sid)}

    def state(c, u, run, cid):
        sid = run["session_id"]
        ev = evidence(c, u, cid, sid)
        project_files = files(c, u, cid, sid)
        reviews = rows(c, u, "task_review", cid, sid)
        tasks = task_states(run, project_files, reviews, ev)
        sections = gate_sections(progress(run.get("sections", []), ev, run.get("completed", {})), tasks)
        eligible_tasks = [t for t in tasks if next(s for s in sections if s["id"] == t["section_id"])["status"] != "locked"]
        current_task = next((t for t in eligible_tasks if t["id"] == run.get("active_task_id")), None)
        current_task = current_task or next((t for t in eligible_tasks if t["section_id"] == run.get("active_section") and t["status"] != "passed" and t["prerequisite_met"]), None)
        final = next((r for r in reversed(reviews) if r["kind"] == "project_review"), None)
        code_complete = bool(tasks and all(t["implementation_current"] for t in tasks) and final
                             and final["status"] == "implemented" and report_valid(final, project_files))
        result = {k: v for k, v in run.items() if k not in {"sections", "material"}}
        result.update(sections=sections, concepts=run.get("material", {}).get("knowledge", {}).get("nodes", []),
            files=project_files, turns=rows(c, u, "guided_turn", cid, sid),
            simulations=rows(c, u, "project_simulation", cid, sid), evidence=ev,
            tasks=tasks, current_task=current_task, task_actions=actions_for(current_task, project_files),
            reviews=[{**r, "current": report_valid(r, project_files)} for r in reviews],
            project_status={"code_complete": code_complete, "knowledge_complete": bool(sections and all(s["status"] == "done" for s in sections)),
                "runtime": "not_verified", "final_review": final}, structure=inspect_structure(project_files))
        return result

    def idle(run):
        pending = run.get("pending")
        if pending and time.time() - pending["started"] < 180:
            fail(409, "本轮教学正在处理，请稍后重试")

    def record_edit(c, u, cid, run, kind, file):
        repo["put"](c, u, "workspace_event", {"session_id": run["session_id"], "kind": kind,
            "file_id": file["id"], "path": file["path"], "revision": file["revision"],
            "workspace_version": run["workspace_version"]}, cid)
        for task in (run.get("blueprint") or {}).get("tasks", []):
            if task["path"].casefold() == file["path"].casefold():
                run.setdefault("task_bindings", {}).setdefault(task["id"], file["id"])

    def prior_candidates(c, u, cid, material):
        candidates = []
        for course in rows(c, u, "course", 0):
            source_cid = course["id"]
            profile = repo["course_graph"](c, u, source_cid)
            for node in profile["nodes"]:
                observed = node.get("assessment")
                if node.get("type") != "topic" or not observed or not observed.get("quote"):
                    continue
                source_material = course_material(rows(c, u, "document", source_cid))
                original = next((n for n in source_material["knowledge"]["nodes"]
                                 if n["id"] == node.get("concept_id")), None)
                for target in material["knowledge"]["nodes"]:
                    names = {normalized(n) for n in [target["label"], *target.get("aliases", [])]}
                    if normalized(node["label"]) not in names:
                        continue
                    candidates.append({"concept_id": target["id"], "concept": target["label"],
                        "source_course_id": source_cid, "source_course": course["name"],
                        "source_event_id": observed.get("event_id"), "source_origin": observed.get("origin"),
                        "source_session_id": observed.get("session_id"),
                        "quote": observed["quote"], "prior_score": node["mastery"], "created": observed.get("created"),
                        "source_summary": (original or {}).get("summary", ""),
                        "target_summary": target["summary"],
                        "confirmed": source_cid == cid,
                        "reason": "同课程同概念的历史学生证据" if source_cid == cid else "待核验的同名概念"})
        return candidates[:30]

    repo["project_priors"] = prior_candidates
    repo["PriorSchema"] = PriorMatches

    @app.post("/api/guided/sessions")
    def create(p: NewProject, u=Depends(auth)):
        if not p.goal.strip() or not p.content.strip():
            fail(422, "请填写学习对话名称与项目目标")
        with repo["db"]() as c:
            repo["get"](c, u, "course", p.course_id)
            docs = rows(c, u, "document", p.course_id)
            selected = p.document_ids or [d["id"] for d in docs]
            if not selected or set(selected) - {d["id"] for d in docs}:
                fail(422, "请先导入并选择本课程资料")
            sid = repo["put"](c, u, "session", {"title": p.content.strip(), "guided": True}, p.course_id)
            repo["put"](c, u, "learning_run", {"session_id": sid, "goal": p.goal.strip(),
                "document_ids": list(dict.fromkeys(selected)), "status": "pending", "version": 1,
                "workspace_version": 0, "sections": [], "material": {}, "priors": [], "completed": {},
                "active_section": "", "action": "clarify", "pending": None}, p.course_id)
        return repo["ok"]({"id": sid, "status": "pending"})

    @app.post("/api/sessions/{sid}/guided/initialize")
    def initialize(sid: int, u=Depends(auth)):
        with repo["db"]() as c:
            run, cid = load(c, u, sid, True)
            if run["status"] == "ready":
                return repo["ok"](state(c, u, run, cid))
            idle(run)
            run["pending"] = {"request_id": "initialize", "started": time.time()}
            save(c, u, run)
            selected = run["document_ids"]
        try:
            for did in selected:
                # Generation itself holds only short transactions, never a model call lock.
                repo["generate_material"](cid, did, u)
            with repo["db"]() as c:
                documents = [repo["get"](c, u, "document", did, cid)[0] for did in selected]
                material = course_material(documents)
                sections = make_sections(material, documents)
                all_ready = all(d.get("material", {}).get("status") == "ready" for d in documents)
                priors = prior_candidates(c, u, cid, material) if all_ready and sections else []
            cross = [(i, row) for i, row in enumerate(priors) if not row["confirmed"]]
            if cross:
                matched, _ = ask({"model": repo["agent_model"]()},
                    "你是历史画像概念映射审核器。仅确认源概念与目标概念的含义和适用语境一致、"
                    "且学生原话确实展示该能力的候选编号。通用同名词、信息不足或语境不同不迁入。",
                    {"candidates": [{"index": i, **row} for i, row in cross]}, PriorMatches)
                allowed = set(matched.indices if matched else [])
                for i, row in cross:
                    row["confirmed"] = i in allowed
                    if row["confirmed"]:
                        row["reason"] = "同名概念与原始学生证据经语境映射审核"
            planned_run = {**run, "sections": sections}
            with repo["db"]() as c:
                baseline_id = repo["put"](c, u, "project_snapshot", {"session_id": sid, "workspace_version": 0,
                    "files": file_map(c, u, cid, sid)}, cid)
            blueprint = build_blueprint(repo["agent_model"](), planned_run, baseline_id) if all_ready and sections else None
            with repo["db"]() as c:
                current, cid = load(c, u, sid, True)
                current.update(pending=None, status="ready" if all_ready and sections else "pending",
                    material=material, sections=sections, priors=[r for r in priors if r["confirmed"]],
                    active_section=sections[0]["id"] if sections else "", version=current["version"] + 1,
                    material_version=fingerprint([{ "id": d["id"], "sha": d.get("sha"),
                        "material": d.get("material")} for d in documents]))
                current["blueprint"] = blueprint
                current["notice"] = "" if current["status"] == "ready" else "资料图谱未就绪或缺少可学习的正文，请在课程资料中核对图谱后重试初始化。"
                current["opening"] = ("本次项目任务：" + current["goal"] +
                    "\n先说说你如何理解这个任务：输入是什么、预期产出是什么，以及怎样判断任务完成？")
                if blueprint:
                    current["opening"] += "\n\n我们将一边理解知识，一边在右侧完成完整代码，计划包括：" + "；".join(t["title"] for t in blueprint["tasks"]) + "。每一步都可以直接打开文件、完成编辑并提交检查。"
                save(c, u, current)
                return repo["ok"](state(c, u, current, cid))
        except Exception:
            with repo["db"]() as c:
                current, _ = load(c, u, sid, True)
                current.update(pending=None, status="pending", notice="初始化未完成，资料与会话已保存，可以重试。")
                save(c, u, current)
            raise

    @app.get("/api/sessions/{sid}/learning-state")
    def get_state(sid: int, u=Depends(auth)):
        with repo["db"]() as c:
            run, cid = load(c, u, sid)
            return repo["ok"](state(c, u, run, cid))

    @app.post("/api/sessions/{sid}/sections/activate")
    def activate(sid: int, p: ActivateInput, u=Depends(auth)):
        with repo["db"]() as c:
            run, cid = load(c, u, sid, True)
            idle(run)
            if run["version"] != p.version:
                fail(409, "学习状态已更新，请刷新后重试")
            target = next((s for s in state(c, u, run, cid)["sections"]
                           if s["id"] == p.section_id), None)
            if not target or target["status"] == "locked":
                fail(409, "该小节尚未解锁")
            run.update(active_section=p.section_id, active_task_id=None, action="diagnose", version=run["version"] + 1)
            save(c, u, run)
            return repo["ok"](state(c, u, run, cid))

    @app.delete("/api/sessions/{sid}/sections/{section_id}/messages")
    def delete_section_messages(sid: int, section_id: str, p: TaskActivation, u=Depends(auth)):
        with repo["db"]() as c:
            run, cid = load(c, u, sid, True)
            idle(run)
            if run["version"] != p.version:
                fail(409, "学习状态已更新，请刷新后重新确认删除")
            if not any(section["id"] == section_id for section in run.get("sections", [])):
                fail(404, "当前项目中没有该小节")
            turns = [turn for turn in rows(c, u, "guided_turn", cid, sid) if turn["section_id"] == section_id]
            for turn in turns:
                c.execute("DELETE FROM items WHERE id=? AND uid=? AND course=? AND kind='guided_turn'",
                          (turn["id"], u, cid))
            if turns:
                run["version"] += 1
                save(c, u, run)
            return repo["ok"](state(c, u, run, cid))

    @app.post("/api/sessions/{sid}/project-plan")
    def prepare_plan(sid: int, p: TaskActivation, u=Depends(auth)):
        """Upgrade an existing learning instance without resetting files or history."""
        with repo["db"]() as c:
            run, cid = load(c, u, sid, True)
            idle(run)
            if run.get("blueprint"):
                return repo["ok"](state(c, u, run, cid))
            if run["status"] != "ready" or run["version"] != p.version:
                fail(409, "请先初始化或刷新学习状态")
            baseline = repo["put"](c, u, "project_snapshot", {"session_id": sid,
                "workspace_version": run["workspace_version"], "files": file_map(c, u, cid, sid)}, cid)
            run["pending"] = {"request_id": "project_plan", "started": time.time()}
            save(c, u, run)
        try:
            plan = build_blueprint(repo["agent_model"](), run, baseline)
            with repo["db"]() as c:
                current, cid = load(c, u, sid, True)
                if current["version"] != run["version"]:
                    fail(409, "学习状态已变化，请重试生成计划")
                current.update(blueprint=plan, pending=None, version=current["version"] + 1)
                save(c, u, current)
                return repo["ok"](state(c, u, current, cid))
        finally:
            with repo["db"]() as c:
                current, _ = load(c, u, sid, True)
                if (current.get("pending") or {}).get("request_id") == "project_plan":
                    current["pending"] = None; save(c, u, current)

    @app.get("/api/sessions/{sid}/project-plan")
    def get_plan(sid: int, u=Depends(auth)):
        with repo["db"]() as c:
            run, cid = load(c, u, sid)
            return repo["ok"](state(c, u, run, cid))

    @app.post("/api/sessions/{sid}/tasks/{task_id}/activate")
    def activate_task(sid: int, task_id: str, p: TaskActivation, u=Depends(auth)):
        with repo["db"]() as c:
            run, cid = load(c, u, sid, True)
            idle(run)
            current = state(c, u, run, cid)
            task = next((t for t in current["tasks"] if t["id"] == task_id), None)
            if not task:
                fail(404, "当前项目中没有该任务")
            section = next(s for s in current["sections"] if s["id"] == task["section_id"])
            if p.version != run["version"] or section["status"] == "locked" or not task["prerequisite_met"]:
                fail(409, "请先完成先修任务或刷新状态")
            run.update(active_task_id=task_id, active_section=task["section_id"], version=run["version"] + 1)
            save(c, u, run)
            return repo["ok"](state(c, u, run, cid))

    @app.post("/api/sessions/{sid}/workspace-actions/execute")
    def execute_action(sid: int, p: ActionInput, u=Depends(auth)):
        with repo["db"]() as c:
            run, cid = load(c, u, sid, True)
            current = state(c, u, run, cid)
            allowed = [a for t in current["tasks"] for a in actions_for(t, current["files"])]
            # Historical create/open links resolve to the current stable binding.
            for t in current["tasks"]:
                for kind in ("create_file", "open_file"):
                    allowed.append({"id": fingerprint([t["id"], kind])[:24], "kind": kind,
                        "task_id": t["id"], "path": t["current_path"], "file_id": t["file_id"], "symbol": t["symbol"]})
            action = next((a for a in allowed if a["id"] == p.action_id), None)
            if not action:
                fail(404, "该项目操作不存在或已失效，请刷新任务")
            task = next(t for t in current["tasks"] if t["id"] == action["task_id"])
            section = next(s for s in current["sections"] if s["id"] == task["section_id"])
            if section["status"] == "locked" or not task["prerequisite_met"]:
                fail(409, "请先完成先修任务")
            if p.workspace_version != run["workspace_version"]:
                fail(409, "工作区已更新，请刷新后重新打开目标")
            if action["kind"] == "review_task":
                fail(422, "请通过任务检查接口提交代码快照")
            file = next((f for f in current["files"] if f["id"] == action["file_id"]), None)
            if not file:
                file = next((f for f in current["files"] if f["path"].casefold() == action["path"].casefold()), None)
            if not file and action["kind"] == "create_file":
                idle(run)
                path = path_or_fail(action["path"])
                check_files(c, u, cid, sid, path, "")
                fid = repo["put"](c, u, "workspace_file", {"session_id": sid, "path": path, "content": "", "revision": 1}, cid)
                file, _ = repo["get"](c, u, "workspace_file", fid, cid)
                run["workspace_version"] += 1
                record_edit(c, u, cid, run, "created", file)
                save(c, u, run)
            if not file:
                fail(404, "目标文件已删除，请刷新任务")
            run.setdefault("task_bindings", {})[task["id"]] = file["id"]
            if task["id"] not in run.get("task_baselines", {}):
                baseline = repo["put"](c, u, "project_snapshot", {"session_id": sid,
                    "workspace_version": run["workspace_version"], "files": file_map(c, u, cid, sid)}, cid)
                run.setdefault("task_baselines", {})[task["id"]] = baseline
            save(c, u, run)
            location = symbol_ranges(file["content"]).get(action["symbol"])
            repo["put"](c, u, "workspace_event", {"session_id": sid, "task_id": task["id"],
                "kind": action["kind"], "file_id": file["id"], "workspace_version": run["workspace_version"]}, cid)
            return repo["ok"]({"state": state(c, u, run, cid), "file_id": file["id"], "path": file["path"],
                "line": location["line"] if location else 1,
                "notice": "已定位当前版本的代码。" if location else "已打开文件；目标符号尚未实现或已改名，可先完成当前任务。"})

    def check_files(c, u, cid, sid, path, content, excluding=None):
        current = files(c, u, cid, sid)
        if any(f["id"] != excluding and f["path"].casefold() == path.casefold() for f in current):
            fail(409, "工作区中已有同名文件")
        if (excluding is None and len(current) >= 30) or sum(len(f["content"]) for f in current if f["id"] != excluding) + len(content) > 180000:
            fail(422, "工作区最多30个文件、共180000字符，请精简后保存")

    def path_or_fail(path):
        try:
            return validate_path(path)
        except ValueError as exc:
            fail(422, str(exc))

    @app.get("/api/sessions/{sid}/files")
    def list_files(sid: int, u=Depends(auth)):
        with repo["db"]() as c:
            _, cid = load(c, u, sid)
            return repo["ok"](files(c, u, cid, sid))

    @app.post("/api/sessions/{sid}/files")
    def new_file(sid: int, p: FileInput, u=Depends(auth)):
        path = path_or_fail(p.path)
        with repo["db"]() as c:
            run, cid = load(c, u, sid, True)
            check_files(c, u, cid, sid, path, p.content)
            fid = repo["put"](c, u, "workspace_file", {"session_id": sid, "path": path, "content": p.content, "revision": 1}, cid)
            run["workspace_version"] += 1
            file, _ = repo["get"](c, u, "workspace_file", fid, cid)
            record_edit(c, u, cid, run, "created", file)
            save(c, u, run)
            return repo["ok"](state(c, u, run, cid))

    @app.put("/api/sessions/{sid}/files/{fid}")
    def edit_file(sid: int, fid: int, p: FileInput, u=Depends(auth)):
        path = path_or_fail(p.path)
        with repo["db"]() as c:
            run, cid = load(c, u, sid, True)
            item, _ = repo["get"](c, u, "workspace_file", fid, cid)
            if item["session_id"] != sid:
                fail(404, "文件不存在")
            if item["revision"] != p.revision:
                fail(409, "文件已在其他窗口修改；草稿已保留，请刷新并核对版本")
            check_files(c, u, cid, sid, path, p.content, fid)
            if item["content"] != p.content or item["path"] != path:
                item.update(path=path, content=p.content, revision=p.revision + 1)
                save(c, u, item)
                run["workspace_version"] += 1
                record_edit(c, u, cid, run, "saved", item)
                save(c, u, run)
            return repo["ok"](state(c, u, run, cid))

    @app.delete("/api/sessions/{sid}/files/{fid}")
    def delete_file(sid: int, fid: int, p: Revision, u=Depends(auth)):
        with repo["db"]() as c:
            run, cid = load(c, u, sid, True)
            item, _ = repo["get"](c, u, "workspace_file", fid, cid)
            if item["session_id"] != sid:
                fail(404, "文件不存在")
            if item["revision"] != p.revision:
                fail(409, "文件版本已更新，请刷新后重试")
            c.execute("DELETE FROM items WHERE uid=? AND id=? AND kind='workspace_file'", (u, fid))
            run["workspace_version"] += 1
            record_edit(c, u, cid, run, "deleted", item)
            save(c, u, run)
            return repo["ok"](state(c, u, run, cid))

    @app.post("/api/sessions/{sid}/simulations")
    def simulate(sid: int, p: SimulateInput, u=Depends(auth)):
        with repo["db"]() as c:
            run, cid = load(c, u, sid, True)
            duplicate = next((s for s in rows(c, u, "project_simulation", cid, sid) if s["request_id"] == p.request_id), None)
            signature = fingerprint(p.model_dump(exclude={"request_id"}))
            if duplicate:
                if duplicate["signature"] != signature:
                    fail(409, "请求编号已用于另一份模拟输入")
                return repo["ok"](duplicate)
            if run["workspace_version"] != p.workspace_version:
                fail(409, "工作区已更新，请保存并重新模拟")
            project = file_map(c, u, cid, sid)
            if p.entry not in project:
                fail(422, "请选择工作区中的入口文件")
            if sum(map(len, project.values())) > 60000:
                fail(422, "完整项目超过模拟上下文上限60000字符，请精简后重试；文件已保存")
            snapshot = {"session_id": sid, "workspace_version": p.workspace_version,
                        "files": project, "hash": fingerprint(project)}
            snapshot_id = repo["put"](c, u, "project_snapshot", snapshot, cid)
        prediction = predict_project(repo["agent_model"](), project, p.entry, p.inputs)
        if prediction is None:
            fail(503, "模型暂不可用，项目已保存；未生成模拟结果")
        with repo["db"]() as c:
            _, cid = load(c, u, sid, True)
            # Concurrent requests with the same key converge to one result.
            duplicate = next((s for s in rows(c, u, "project_simulation", cid, sid) if s["request_id"] == p.request_id), None)
            if duplicate:
                if duplicate["signature"] != signature:
                    fail(409, "请求编号已被其他模拟使用")
                return repo["ok"](duplicate)
            data = {"session_id": sid, "request_id": p.request_id, "signature": signature,
                "snapshot_id": snapshot_id, "workspace_version": p.workspace_version,
                "entry": p.entry, "inputs": p.inputs, "prediction": prediction}
            data["id"] = repo["put"](c, u, "project_simulation", data, cid)
            return repo["ok"](data)

    @app.post("/api/sessions/{sid}/guided/messages")
    def send(sid: int, p: TurnInput, u=Depends(auth)):
        if p.kind == "message" and not p.content.strip():
            fail(422, "请输入回答或问题")
        with repo["db"]() as c:
            run, cid = load(c, u, sid, True)
            if run["status"] != "ready":
                fail(409, "请先完成学习初始化")
            signature = fingerprint(p.model_dump(exclude={"version", "workspace_version"}))
            old = next((t for t in [*rows(c, u, "guided_turn", cid, sid),
                                   *rows(c, u, "guided_branch_receipt", cid, sid)]
                        if t["request_id"] == p.request_id), None)
            if old and old["signature"] != signature:
                fail(409, "请求编号已用于另一条消息")
            if old and old["status"] == "done":
                return repo["ok"](state(c, u, run, cid))
            idle(run)
            if old and old["committed_version"] != run["version"]:
                fail(409, "后续学习已推进，请用新一轮回答重新验证")
            if not old and run["version"] != p.version:
                fail(409, "学习状态已更新，请刷新后重试")
            if run["workspace_version"] != p.workspace_version:
                fail(409, "工作区已更新，请保存后重试")
            project_files = files(c, u, cid, sid)
            project = {f["path"]: f["content"] for f in project_files}
            if sum(map(len, project.values())) > 60000:
                fail(422, "完整项目超过分析上限60000字符，请精简后继续；文件已保存")
            before_state = state(c, u, run, cid)
            task = next((t for t in before_state["tasks"] if t["id"] == p.task_id), None) if p.task_id else before_state["current_task"]
            if p.task_id and not task:
                fail(404, "当前项目没有该任务")
            if p.kind != "message" and not run.get("blueprint"):
                fail(409, "请先生成项目实现计划")
            if p.kind == "task_review" and not task:
                fail(422, "请先选择要检查的任务")
            section_id = task["section_id"] if task else run["active_section"]
            section = next(s for s in run["sections"] if s["id"] == section_id)
            public_section = next(s for s in before_state["sections"] if s["id"] == section_id)
            if public_section["status"] == "locked" or (task and not task["prerequisite_met"]):
                fail(409, "请先完成当前小节或先修任务")
            selected = None
            if p.selection:
                selected_file = next((f for f in project_files if f["id"] == p.selection.file_id), None)
                if not selected_file:
                    fail(404, "所选代码文件不属于当前会话")
                if selected_file["revision"] != p.selection.revision:
                    fail(409, "所选代码的文件版本已变化，请重新选择")
                if not 0 <= p.selection.start < p.selection.end <= len(selected_file["content"]) or p.selection.end - p.selection.start > 6000:
                    fail(422, "请选择有效的代码范围（最多6000字符）")
                selected = {"file_id": selected_file["id"], "path": selected_file["path"], "revision": selected_file["revision"],
                            "text": selected_file["content"][p.selection.start:p.selection.end]}
            simulated = None
            if p.simulation_id:
                simulated, _ = repo["get"](c, u, "project_simulation", p.simulation_id, cid)
                if simulated["session_id"] != sid:
                    fail(404, "模拟记录不存在")
                if simulated["workspace_version"] != run["workspace_version"]:
                    fail(409, "模拟结果对应历史文件版本，请重新模拟后引用")
            snapshot_id = repo["put"](c, u, "project_snapshot", {"session_id": sid,
                "workspace_version": run["workspace_version"], "files": project, "hash": fingerprint(project)}, cid)
            baseline = None
            if task:
                baseline, _ = repo["get"](c, u, "project_snapshot", task["baseline_snapshot_id"], cid)
                if baseline["session_id"] != sid:
                    fail(404, "任务基线不属于当前项目")
            history = [{"student": t["question"], "teacher": t.get("reply", {}).get("content", "")}
                       for t in rows(c, u, "guided_turn", cid, sid) if t["status"] == "done"]
            turn = {"session_id": sid, "request_id": p.request_id, "signature": signature,
                "question": p.content.strip() or ("提交整个项目检查" if p.kind == "project_review" else "提交任务检查：" + task["title"]),
                "student_text": p.content, "kind": p.kind, "task_id": task["id"] if task else None,
                "request_task_id": p.task_id,
                "selection": p.selection.model_dump() if p.selection else None,
                "section_id": section["id"], "snapshot_id": snapshot_id, "workspace_version": run["workspace_version"],
                "simulation_id": p.simulation_id, "previous_action": old.get("previous_action", run["action"]) if old else run["action"],
                "status": "processing", "committed_version": run["version"], "changes": []}
            if old:
                turn["id"] = old["id"]
                c.execute("UPDATE items SET kind='guided_turn' WHERE id=? AND uid=? AND course=?", (turn["id"], u, cid))
                save(c, u, turn)
            else:
                turn["id"] = repo["put"](c, u, "guided_turn", turn, cid)
            run["pending"] = {"request_id": p.request_id, "started": time.time()}
            save(c, u, run)
            existing = evidence(c, u, cid, sid)
            reports = rows(c, u, "task_review", cid, sid)
            context = workspace_context(run, project_files, baseline, task, reports, selected)
        try:
            if p.kind == "message":
                route = classify_mainline(repo["agent_model"](), p.content, run["goal"],
                    {"section": section["title"], "objective": section["objective"],
                     "current_question": history[-1]["teacher"] if history else run.get("opening"),
                     "action": run["action"]}, run["material"]["knowledge"], history)
                if route["route"] == "branch":
                    content, branch_status = answer_branch(repo["agent_model"](), p.content, run["goal"],
                        section["objective"], history, run["material"]["knowledge"])
                    # Only independently assessed student statements may update the portrait.
                    with repo["db"]() as c:
                        documents = rows(c, u, "document", cid)
                    candidates = repo["assessment_candidates"](documents, p.content, [], None)
                    try:
                        assessment = repo["assess_dialogue"](p.content, candidates, history[-3:]) if candidates else None
                    except (ValueError, OSError):
                        assessment = None
                    observations = assessment["data"].get("observations", []) if assessment else []
                    with repo["db"]() as c:
                        current, _ = load(c, u, sid, True)
                        if (current["version"] != run["version"] or current["workspace_version"] != run["workspace_version"]
                                or (current.get("pending") or {}).get("request_id") != p.request_id):
                            fail(409, "分支答疑期间学习状态发生变化，请刷新重试")
                        if observations:
                            repo["put"](c, u, "branch_profile_evidence", {"session_id": sid,
                                "observations": observations, "action": "branch_profile"}, cid)
                        receipt = {"id": turn["id"], "session_id": sid, "request_id": p.request_id,
                            "signature": signature, "status": "done" if branch_status == "model" else "pending",
                            "committed_version": current["version"] + 1}
                        c.execute("UPDATE items SET kind='guided_branch_receipt' WHERE id=? AND uid=? AND course=?",
                                  (turn["id"], u, cid))
                        save(c, u, receipt)
                        current.update(version=current["version"] + 1, pending=None)
                        save(c, u, current)
                        if observations:
                            repo["save_profile"](c, u, cid)
                        result = state(c, u, current, cid)
                        result["ephemeral_branch"] = {"question": p.content, "content": content,
                            "reason": route["reason"], "status": branch_status,
                            "resume": section["title"], "profile_updated": bool(observations),
                            "request_id": p.request_id, "history_retained": False}
                        return repo["ok"](result)
            review = None
            prepared_reports = []
            actions = actions_for(task, project_files)
            if p.kind != "message":
                review = review_implementation(repo["agent_model"](), run, task if p.kind == "task_review" else None,
                                               project_files, context, p.kind)
                scope, scope_all = covered_files(project_files, review["bound_file_ids"], whole=p.kind == "project_review", with_scope=True)
                review.update(session_id=sid, kind=p.kind, task_id=task["id"] if p.kind == "task_review" else None,
                    plan_version=run["blueprint"]["version"], snapshot_id=snapshot_id, workspace_version=run["workspace_version"],
                    baseline_snapshot_id=task["baseline_snapshot_id"] if task else None, event_id=turn["id"],
                    covered_files=scope, scope_all=scope_all)
                prepared_reports.append(review)
                if p.kind == "project_review" and review["status"] == "implemented":
                    for planned in run["blueprint"]["tasks"]:
                        findings = [f for f in review["findings"] if f["task_id"] == planned["id"]]
                        ids = [f["id"] for f in project_files if any(r.get("path") == f["path"] for r in findings)]
                        task_scope, task_scope_all = covered_files(project_files, ids, with_scope=True)
                        prepared_reports.append({**review, "kind": "task_review", "task_id": planned["id"], "findings": findings,
                            "bound_file_ids": ids, "covered_files": task_scope, "scope_all": task_scope_all,
                            "next_question": planned["explanation"]})
            diagnosis = {}
            candidates, assessment_status = (assess(repo["agent_model"](), run, section, p.content, project,
                turn["previous_action"], context, diagnosis) if p.content.strip() else ([], "not_requested"))
            turn["intent"] = diagnosis.get("intent", p.kind)
            run["intent"] = turn["intent"]
            # A successful independent implementation review is code evidence only.
            for report in prepared_reports:
                if report["kind"] != "task_review" or report["status"] != "implemented":
                    continue
                reviewed_task = next(t for t in run["blueprint"]["tasks"] if t["id"] == report["task_id"])
                reviewed_section = next(s for s in run["sections"] if s["id"] == reviewed_task["section_id"])
                if "implementation" not in reviewed_section["weights"]:
                    continue
                finding = next(f for f in report["findings"] if f["status"] == "passed")
                for concept in reviewed_task["concept_ids"]:
                    candidates.append({"concept_id": concept, "dimension": "implementation", "source": "code",
                        "file": finding["path"], "quote": finding["quote"], "score": 85, "reason": finding["reason"],
                        "section_id": reviewed_section["id"], "weight": 2, "verification": False,
                        "rubric_version": reviewed_section["rubric_version"], "task_id": reviewed_task["id"]})
            accepted, known = [], {r["source_key"] for r in existing}
            for item in candidates:
                item["task_id"] = item.get("task_id") or (task["id"] if task else None)
                if item["source"] == "code":
                    source = fingerprint(project[item["file"]])
                elif task:
                    scope = covered_files(project_files, [task["file_id"]] if task["file_id"] else [])
                    source = fingerprint([p.content.strip(), scope])
                else:
                    source = fingerprint(p.content.strip())
                item["verification"] = item["verification"] and turn["intent"] == "answer" and item["concept_id"] in run.get("target_concepts", [])
                item["source_key"] = fingerprint([item["section_id"], item["concept_id"], item["dimension"], item["source"], source, item["task_id"]])
                if item["source_key"] in known:
                    continue
                known.add(item["source_key"])
                source_section = next(s for s in run["sections"] if s["id"] == item["section_id"])
                accepted.append({**item, "event_id": turn["id"], "session_id": sid, "snapshot_id": snapshot_id,
                    "citations": source_section["sources"][:3], "code_context": file_fingerprints(project_files)})
            combined_reports = reports + prepared_reports
            candidate_tasks = task_states(run, project_files, combined_reports, [*existing, *accepted])
            candidate_state = gate_sections(progress(run["sections"], [*existing, *accepted], run["completed"]), candidate_tasks)
            if review:
                reply = {"action": "verify" if review["status"] == "implemented" else "code", "target_concepts": section["concept_ids"],
                    "content": f"我检查了工作区 v{run['workspace_version']}（快照 #{snapshot_id}）。\n" + review["feedback"] + "\n\n" + review["next_question"],
                    "task_id": task["id"] if task else "", "workspace_actions": actions, "citations": [], "file": "", "line": 1}
                failed = next((f for f in review["findings"] if f.get("path") in project), None)
                if failed:
                    reply.update(file=failed["path"], line=failed.get("line", 1))
                reply_status = "review"
                success = review["status"] != "unavailable"
            else:
                reply, reply_status = teach(repo["agent_model"](), run, section, p.content, project, history,
                                            candidate_state, simulated, context, actions)
                reply["workspace_actions"] = reply.get("workspace_actions") or actions
                success = assessment_status == "model" and reply_status == "model"
            with repo["db"]() as c:
                current, cid = load(c, u, sid, True)
                if (current["version"] != run["version"] or current["workspace_version"] != run["workspace_version"]
                        or (current.get("pending") or {}).get("request_id") != p.request_id):
                    fail(409, "处理期间学习状态或文件已更新，回答已保存，请刷新后重试本轮")
                before = gate_sections(progress(current["sections"], existing, current["completed"]),
                    task_states(current, project_files, reports, existing))
                for report in prepared_reports:
                    report_id = repo["put"](c, u, "task_review", report, cid)
                    if report is review:
                        turn["review_id"] = report_id
                    if report["kind"] == "task_review" and report["bound_file_ids"]:
                        current.setdefault("task_bindings", {})[report["task_id"]] = report["bound_file_ids"][0]
                if success:
                    for item in accepted:
                        if review:
                            item["review_id"] = turn["review_id"]
                        repo["put"](c, u, "learning_evidence", item, cid)
                    after = candidate_state
                    for new, previous in zip(after, before):
                        if new["score"] != previous["score"] or new["coverage"] != previous["coverage"]:
                            turn["changes"].append({"section": new["title"], "before": previous["score"],
                                "after": new["score"], "coverage": new["coverage"]})
                        if new["eligible"] and new["id"] not in current["completed"]:
                            current["completed"][new["id"]] = {"event_id": turn["id"], "score": new["score"], "created": time.time()}
                            turn["unlocked"] = True
                    if current.get("intake"):
                        introduced = current.setdefault("introduced", {}).setdefault(section_id, [])
                        if reply["action"] in {"explain", "verify", "review", "code"} and turn["intent"] not in {"slow","question","example"}:
                            for key in reply["target_concepts"]:
                                if key not in introduced:
                                    introduced.append(key)
                        if section_id in current["completed"] and turn.get("unlocked"):
                            next_section = next((s for s in current["sections"] if s["id"] not in current["completed"]
                                and all(k in current["completed"] for k in s["prerequisites"])), None)
                            if next_section:
                                current.update(active_section=next_section["id"], active_task_id=None)
                                reply.update(action="clarify", target_concepts=[], workspace_actions=[],
                                    content=reply["content"] + "\n\n下一阶段 · " + next_section["title"] + "\n" + next_section["problem"])
                    current["action"] = reply["action"]
                    current["target_concepts"] = reply["target_concepts"]
                    if task and next(t for t in candidate_tasks if t["id"] == task["id"])["status"] == "passed":
                        current["active_task_id"] = None
                elif not review:
                    reply["content"] = "本轮回答与代码已保存，模型评估暂未完成；分数和解锁保持原状态。请点击本轮下方的重试。"
                current.update(version=current["version"] + 1, pending=None)
                turn.update(reply=reply, metrics=reply_metrics(), status="done" if success else "pending", committed_version=current["version"],
                    assessment_status=assessment_status, reply_status=reply_status)
                save(c, u, turn)
                save(c, u, current)
                if success:
                    repo["save_profile"](c, u, cid)
                return repo["ok"](state(c, u, current, cid))
        except Exception:
            with repo["db"]() as c:
                current, _ = load(c, u, sid, True)
                if (current.get("pending") or {}).get("request_id") == p.request_id:
                    current["pending"] = None
                    save(c, u, current)
                    turn.update(status="pending", metrics=reply_metrics(), committed_version=current["version"], changes=[], unlocked=False,
                        reply={"action": "diagnose", "content": "本轮未完成提交，回答和代码快照已保存；请重试评估。",
                               "citations": [], "file": "", "line": 1, "target_concepts": []})
                    save(c, u, turn)
            raise

    @app.post("/api/sessions/{sid}/tasks/{task_id}/review")
    def task_review(sid: int, task_id: str, p: TurnInput, u=Depends(auth)):
        return send(sid, p.model_copy(update={"kind": "task_review", "task_id": task_id}), u)

    @app.post("/api/sessions/{sid}/project-review")
    def project_review(sid: int, p: TurnInput, u=Depends(auth)):
        return send(sid, p.model_copy(update={"kind": "project_review", "task_id": None}), u)
