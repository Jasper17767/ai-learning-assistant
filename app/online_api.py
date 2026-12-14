import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import Depends
from pydantic import BaseModel, Field

from .model import current_config, model_context, reply_metrics
from .online_learning import PASS_THRESHOLD, RUBRIC, STANDARD_VERSION, build_online_material


pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="course-research")
ACTIVE = {"queued", "planning", "searching", "collecting", "reviewing_sources", "generating", "evaluating"}


class ResearchInput(BaseModel):
    goal: str = Field(min_length=8, max_length=2400)


def public_job(job, full=False):
    visible = {key: value for key, value in job.items() if key not in {"sources", "attempts", "draft_document"}}
    if full:
        visible.update({key: job.get(key, []) for key in ("sources", "attempts")})
    visible["elapsed_seconds"] = round((job.get("finished_at") or time.time()) - job["started_at"], 1)
    return visible


def install_research_api(main):
    app, user = main.app, main.user
    code_files = ("model.py", "online_api.py", "online_learning.py", "web_sources.py", "knowledge_quality.py", "course_material.py", "learning.py")
    code_fingerprint = hashlib.sha256(b"".join((main.ROOT / "app" / name).read_bytes() for name in code_files)).hexdigest()

    def recover_interrupted_research():
        with main.db() as connection:
            for row in connection.execute("SELECT id,uid,body FROM items WHERE kind='research_run'").fetchall():
                job = json.loads(row["body"])
                if job.get("status") in ACTIVE:
                    job.update(status="interrupted", message="服务重启中断了联网构建，已保留执行记录，请重新提交目标", finished_at=time.time())
                    main.update_body(connection, row["uid"], row["id"], job)

    previous_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def research_lifespan(application):
        recover_interrupted_research()
        async with previous_lifespan(application) as state:
            yield state

    app.router.lifespan_context = research_lifespan

    def update_job(uid, cid, job_id, changes=None, event=None):
        with main.db() as connection:
            job, _ = main.get(connection, uid, "research_run", job_id, cid)
            if changes:
                job.update(changes)
            if event:
                job.setdefault("events", []).append({"at": time.time(), **event})
            main.update_body(connection, uid, job_id, job)
            return job

    def execute(uid, cid, job_id, document_id, goal, settings):
        with model_context(settings):
            try:
                def progress(stage, message, details=None):
                    update_job(uid, cid, job_id, {"status": stage, "message": message},
                               {"stage": stage, "message": message, "details": details or {}})

                def save_artifact(name, value):
                    update_job(uid, cid, job_id, {name: value})

                document = build_online_material(goal, document_id, progress, save_artifact)
                metrics = reply_metrics()
                document["material"]["metrics"] = metrics
                document["research_id"] = job_id
                document["sha"] = hashlib.sha256(json.dumps(document["chunks"], ensure_ascii=False).encode()).hexdigest()
                with main.db() as connection:
                    main.lock_course(connection, uid, cid)
                    job, _ = main.get(connection, uid, "research_run", job_id, cid)
                    main.get(connection, uid, "research_document", document_id, cid)
                    connection.execute("UPDATE items SET kind='document',body=? WHERE id=? AND uid=? AND course=? AND kind='research_document'",
                                       (json.dumps(document, ensure_ascii=False), document_id, uid, cid))
                    job.update(status="ready", message="资料与图谱已通过质量验收，课程可开始学习",
                               document_id=document_id, finished_at=time.time(), metrics=metrics)
                    main.update_body(connection, uid, job_id, job)
                    main.save_profile(connection, uid, cid)
            except Exception as error:
                try:
                    message = str(error) if isinstance(error, ValueError) else "联网研究暂未完成（" + type(error).__name__ + "），请查看执行记录后重试"
                    update_job(uid, cid, job_id, {"status": "failed", "message": message[:1200],
                               "finished_at": time.time(), "metrics": reply_metrics()},
                               {"stage": "failed", "message": message[:1200]})
                except Exception:
                    main.log.warning("Online course research could not persist job %s", job_id)

    @app.post("/api/courses/{cid}/research", status_code=202)
    def start_research(cid: int, payload: ResearchInput, uid=Depends(user)):
        goal = payload.goal.strip()
        if len(goal) < 8:
            main.fail(422, "请具体描述学习目标，至少8个字符")
        config = current_config()
        if not config["api_key"] or config["provider"] != "deepseek":
            main.fail(422, "请先在模型与 API Key 中配置 DeepSeek，联网课程使用 deepseek-flash")
        settings = {"provider": "deepseek", "model": "deepseek-flash", "keys": {"deepseek": config["api_key"]}}
        with main.db() as connection:
            main.lock_course(connection, uid, cid)
            for previous in main.items(connection, uid, "research_run", cid):
                if previous["status"] in ACTIVE and time.time() - previous["started_at"] < 2400:
                    main.fail(409, "当前课程已有联网构建任务，请等待完成")
            job = {"goal": goal, "status": "queued", "message": "已提交，准备分析学习目标",
                   "started_at": time.time(), "events": [], "model": "deepseek-flash",
                   "code_fingerprint": code_fingerprint,
                   "standard": STANDARD_VERSION, "rubric": {**RUBRIC, "structure": 10, "provenance": 10, "cognitive_readiness": 10},
                   "threshold": PASS_THRESHOLD, "comparison": ">"}
            document_id = main.put(connection, uid, "research_document", {"name": "联网研究草稿", "chunks": []}, cid)
            job_id = main.put(connection, uid, "research_run", job, cid)
        pool.submit(execute, uid, cid, job_id, document_id, goal, settings)
        return main.ok({"id": job_id, **job})

    @app.get("/api/courses/{cid}/research")
    def list_research(cid: int, uid=Depends(user)):
        with main.db() as connection:
            main.get(connection, uid, "course", cid)
            jobs = main.items(connection, uid, "research_run", cid)
        return main.ok([public_job(job) for job in jobs])

    @app.get("/api/courses/{cid}/research/{job_id}")
    def read_research(cid: int, job_id: int, full: bool = False, uid=Depends(user)):
        with main.db() as connection:
            main.get(connection, uid, "course", cid)
            job, _ = main.get(connection, uid, "research_run", job_id, cid)
        return main.ok(public_job(job, full))
