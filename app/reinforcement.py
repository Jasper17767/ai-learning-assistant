"""Grounded follow-up tasks for the current studio section."""

import re

from pydantic import Field

from .agents import Output, ask


class Reinforcement(Output):
    slot: int = Field(ge=1)
    prompt: str = Field(min_length=15, max_length=500)
    evidence_quote: str = Field(min_length=6, max_length=180)
    rubric: list[str] = Field(min_length=2, max_length=4)
    reason: str = Field(min_length=5, max_length=180)


class Review(Output):
    answerable: bool
    aligned: bool
    no_answer_leak: bool


def create_reinforcement(model, block, profile, previous):
    slots = [{
        "slot": i, "topic": q["topic"] or block["title"],
        "evidence": q["evidence"]["snippet"],
        "checkpoint": q["prompt"],
        "last_feedback": (q.get("last_attempt") or {}).get("feedback"),
        "status": ((q.get("last_attempt") or {}).get("assessment") or {}).get("status"),
    } for i, q in enumerate(block["questions"], 1) if q.get("evidence")]
    context = {"unit": block["title"], "slots": slots, "learner": profile,
               "previous_tasks": previous[-6:]}
    draft, _ = ask(
        {"model": model},
        "你是本节巩固练习智能体。优先针对最近未通过的能力和反馈出一道小规模迁移题；"
        "没有错因时做具体应用或结果预测，已掌握时变换情境。选一个 slot，以其原文为唯一依据。"
        "题干明确对象、给定条件和预期学生产出。不能重复 previous_tasks 或要求学生泛泛讲一个要点、"
        "摘录一句原文、判断是否出自原文。不能需要真实代码运行、GPU或课外资料。"
        "不泄漏答案。evidence_quote 逐字来自 slot；rubric 列出具体评分要点；reason 说明选择此题的真实依据。",
        context, Reinforcement, max_tokens=1300,
    )
    allowed = {slot["slot"] for slot in slots}
    if not draft or draft.slot not in allowed:
        return None
    source = block["questions"][draft.slot - 1]["evidence"]
    if (draft.evidence_quote not in source["snippet"]
            or any(not 4 <= len(point.strip()) <= 180 for point in draft.rubric)
            or len(set(draft.rubric)) != len(draft.rubric)
            or draft.prompt in previous
            or draft.prompt in {slot["checkpoint"] for slot in slots}
            or re.search(r"一个要点|引用一句|是否出自|选一个概念", draft.prompt)):
        return None
    review, _ = ask(
        {"model": model},
        "审核这道巩固题。确认仅凭给定原文和题设能作答，题目具体且与待补能力及评分要点一致，"
        "题干未泄漏答案且不重复已有题。不合格的项为 false。",
        {**context, "task": draft.model_dump()}, Review, max_tokens=250,
    )
    if not review or not all(review.model_dump().values()):
        return None
    return draft, source, block["questions"][draft.slot - 1].get("concept_id")
