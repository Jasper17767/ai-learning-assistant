"""Personalized interventions and review for the learning studio."""

import hashlib
import re
from typing import Literal

from pydantic import Field

from .agents import Output, ask, source_payload, update, valid_citations


class StudioRoute(Output):
    mode: Literal["rag", "socratic", "teach", "open"]
    role: Literal["peer", "tutee", "challenger", "control"] = "peer"


def choose_dialogue(model, context, refs, profile, *, card_kind="", history=(), quoted_code=False):
    # Open knowledge is deliberately opt-in and never substitutes for course evidence.
    explicit_open = bool(re.search(r"课外|拓展|开放解释|外部知识|不限于(?:本课|课内)|一般(?:知识|原理)|outside (?:the )?course", context["question"], re.I))
    choices = ["rag", "socratic", "teach", *(["open"] if explicit_open else [])]
    route, status = ask(
        {"model": model},
        "你是学习对话路由智能体。根据卡片目标、本轮输入、真实画像和最近对话，选择 mode 和 role。"
        "rag：查定义、核对资料、低掌握时澄清概念，或定位代码问题；socratic：已有思路，需要澄清推理或判断边界；"
        "teach：学生在讲解、复盘或准备迁移，探索时 peer、系统梳理时 tutee、提出具体论证后可用 challenger，"
        "control 只用于用户明确要求中性记录。open 仅用于明确的课外拓展，且标明未由教材核验。"
        "不要只看分数或把历史角色占比视为固定偏好。不连续追问已明确要求解释的学生，仅选择允许的模式。",
        {"allowed": choices, "card_kind": card_kind, "question": context["question"],
         "card": context.get("card"), "learner": profile, "code_question": quoted_code,
         "sources": source_payload(refs)[:3], "recent_turns": list(history)[-4:]}, StudioRoute, max_tokens=220,
    )
    if route and route.mode in choices and (route.mode != "teach" or route.role != "control"):
        return route.mode, route.role if route.mode == "teach" else "peer", status
    question = context["question"]
    if route and route.mode == "teach" and route.role == "control" and re.search(r"只记录|中性记录|无需反馈", question):
        return "teach", "control", status
    if explicit_open and not quoted_code:
        return "open", "peer", "rule"
    if quoted_code or re.search(r"是什么|什么是|不懂|看不懂|请解释|为什么报错|如何区分", question):
        return "rag", "peer", "rule"
    if re.search(r"我(?:来讲|理解是|的理解|认为|可以解释)|复盘|总结给你", question):
        mastery = [node["mastery"] for node in profile.get("topics", []) if node.get("mastery") is not None]
        return "teach", "tutee" if mastery and min(mastery) >= 75 else "peer", "rule"
    if card_kind in {"checkpoint", "practice"} or re.search(r"思路|反例|假设|如果", question):
        return "socratic", "peer", "rule"
    return "rag", "peer", "rule"


CARD_KINDS = {"explain": "资料讲解", "compare": "概念对比", "summarize": "章节总结",
              "plan": "学习计划", "practice": "迁移练习"}
from .guided import valid_checkpoint_prompt

QUESTION_KINDS = {"mechanism": "解释机制", "compare": "辨析概念", "predict": "预测结果",
                  "apply": "应用判断", "debug": "排查问题", "procedure": "判断步骤"}


class StudioCard(Output):
    kind: Literal["explain", "compare", "summarize", "plan", "practice"]
    title: str = Field(min_length=4, max_length=80)
    reason: str = Field(min_length=5, max_length=120)
    content: str = Field(min_length=20, max_length=800)
    opener: str = Field(min_length=5, max_length=180)


class StudioQuestion(Output):
    slot: int = Field(ge=1)
    kind: Literal["mechanism", "compare", "predict", "apply", "debug", "procedure"]
    prompt: str = Field(min_length=14, max_length=320)
    evidence_quote: str = Field(min_length=6, max_length=180)
    rubric: list[str] = Field(min_length=2, max_length=4)


class StudioDraft(Output):
    cards: list[StudioCard] = Field(max_length=2)
    questions: list[StudioQuestion] = Field(max_length=16)


class StudioReview(Output):
    reject_cards: list[int] = Field(max_length=2)
    reject_slots: list[int] = Field(max_length=16)


def studio_focus(board):
    data = board["data"]
    cognitive = data["learner"]["cognitive_state"]
    gaps = []
    for item in data["skills"]:
        observed = cognitive.get(item["key"], {})
        mastery = observed.get("mastery")
        need = ("补强" if item["status"] == "retry" or (mastery is not None and mastery < 80)
                else "迁移" if item["status"] == "passed" or mastery is not None else "诊断")
        gaps.append({"slot": item["key"], "topic": item["topic"], "mastery": mastery, "need": need})
    return update(board, "studio_scheduler", details={"skills": len(gaps)}, focus=gaps)


def studio_draft(board):
    data = board["data"]
    draft, status = ask(
        board, "你是学习工作台教学调度与内容起草智能体。先依次核对小节目标、正文、画像和近期真实评估，"
        "只投放能补当前缺口的 1–2 张卡片，必要时可不投放。不要求学生填写生成主题。"
        "低掌握适合讲解；两个有资料依据、易混淆的概念适合对比；掌握较高适合迁移练习或复盘。"
        "卡片正文每个关键结论带 [编号]，只用给定来源；给明确的卡内起始提问。迁移练习不直接给答案。"
        "逐个为给定 slot 改写检查点，保留该知识点或能力的覆盖范围，题干写清具体对象、条件和要作出的判断。"
        "优先用本节的公式、流程、代码或具体案例做预测、对比、解释因果、应用或排错。"
        "禁止『说一个要点』『引用一句』式空泛题，禁止把答案写进题干，不要求课外知识或实际运行代码。"
        "小结、鼓励语、学习建议、进阶方向和完整代码汇总不作为考核目标。"
        "代码题必须给出具体操作及其完整依赖上下文，不得仅据 import 或截断代码出题。"
        "每题 evidence_quote 必须逐字摘自该 slot 的 evidence；rubric 写 2–4 个针对题干的评分要点，学生不看评分答案。"
        "可以自造小规模题设，但不能把题设说成教材事实。已有卡片的教学目标不再重复。"
        "bridges 是图谱确认的补强关系。只要存在复习关系，优先用一张卡片说明两个知识点怎样连接，"
        "明确两者名称并引用各自证据。带 target 的 slot 要在同一道题中明确提到两个知识点，"
        "要求用待补知识解释当前知识的具体情境。通过过检查点不代表无需巩固。",
        {key: data[key] for key in ("unit", "sources", "slots", "signals", "existing_cards", "learner", "focus", "bridges")},
        StudioDraft, max_tokens=5200,
    )
    return update(board, "studio_content_drafter", status, draft=draft.model_dump() if draft else None)


def studio_review(board):
    data = board["data"]
    draft = data["draft"]
    if not draft:
        return update(board, "studio_learner_simulator", "fallback", cards=[], questions={}, reviewed=False)
    if not (draft["cards"] or draft["questions"]):
        return update(board, "studio_learner_simulator", "rule", cards=[], questions={}, reviewed=not data["slots"])
    review, status = ask(
        board, "你是学习者模拟与教研审核智能体。用画像模拟练习难度，但不得伪造掌握度。"
        "审核卡片是否补当前缺口、与小节一致且不泄漏检查点答案；审核每题是否具体、条件完整、"
        "证据足以评分、rubric 与题干一致且没有泄漏答案。关联题必须用到两端知识和正确的图谱关系。"
        "逐题模拟能否仅依所给原文作答；只有 import、代码被截断、对象不明确或仅询问学习方向的题一律拒绝。"
        "小结感想、鼓励语、进阶建议不属于知识考核；rubric 每个评分点都必须能在来源中找到依据。"
        "reject_cards 返回被拒绝卡片从 1 开始的下标；"
        "reject_slots 返回不合格题的 slot，合格不填。仅审查，不代学生答题。",
        {"learner": data["learner"], "unit": data["unit"], "sources": data["sources"],
         "slots": data["slots"], "focus": data["focus"], "bridges": data["bridges"], "draft": draft}, StudioReview, max_tokens=950,
    )
    if not review:
        return update(board, "studio_learner_simulator", status, cards=[], questions={}, reviewed=False)
    return update(board, "studio_learner_simulator", status,
                  cards=[card for i, card in enumerate(draft["cards"], 1) if i not in review.reject_cards],
                  questions={q["slot"]: q for q in draft["questions"] if q["slot"] not in review.reject_slots},
                  reviewed=True)


def studio_validate(board):
    data = board["data"]
    refs = data["refs"]
    cards = []
    for card in data["cards"]:
        if not valid_citations(card["content"], set(range(1, len(refs) + 1))):
            continue
        identifier = hashlib.sha256((card["kind"] + ":" + card["title"]).encode()).hexdigest()[:16]
        bridge_keys = [bridge["key"] for bridge in data["bridges"]
                       if bridge["topic"] in card["content"] and bridge["current_topic"] in card["content"]
                       and all(f"[{number}]" in card["content"] for number in bridge["sources"])]
        cards.append({**card, "id": identifier, "citations": refs, "bridge_keys": bridge_keys})
    questions = {}
    for slot, question in data["questions"].items():
        if not 1 <= slot <= len(data["slots"]):
            continue
        source = data["slots"][slot - 1]
        prompt = question["prompt"]
        if source.get("target") and (source["target"] not in prompt or source["topic"] not in prompt):
            continue
        if (question["evidence_quote"] not in source["evidence"]
                or not valid_checkpoint_prompt(prompt, source['evidence'])
                or not all(4 <= len(point.strip()) <= 180 for point in question["rubric"])
                or len(set(question["rubric"])) != len(question["rubric"])):
            continue
        questions[source["key"]] = {**question, "reason": QUESTION_KINDS[question["kind"]]}
    # Graph-authored prompts give an explicit connection when a model omits a
    # bridge. They do not add new claims beyond the stored relation and sources.
    if data["reviewed"]:
        for bridge in data["bridges"]:
            old, current = bridge["topic"], bridge["current_topic"]
            left, right = bridge["sources"]
            key = bridge["key"]
            if not any(key in card["bridge_keys"] for card in cards):
                title = f"{current}中的{old}"
                cards.append({
                    "id": hashlib.sha256(key.encode()).hexdigest()[:16], "kind": "explain", "title": title,
                    "reason": f"图谱关系：{bridge['relation']}。{old}目前掌握度 {bridge['mastery']}/100，请结合本节再用一次。",
                    "content": f"先回顾「{old}」的依据 [{left}]，再到本节「{current}」中确认它在哪个环节用得上 [{right}]。",
                    "opener": f"本节哪个条件下需要用到「{old}」来理解「{current}」？",
                    "citations": refs, "bridge_keys": [key],
                })
            if key not in questions and any(slot["key"] == key for slot in data["slots"]):
                questions[key] = {
                    "kind": "apply", "reason": QUESTION_KINDS["apply"],
                    "prompt": f"用本节「{current}」中的例子或步骤，标出何时需要考虑「{old}」，说明它怎样影响你的判断，并指出这个联系的适用范围。",
                    "rubric": [f"准确说明「{old}」并定位它在本节情境中的作用",
                               f"说明「{current}」例子中的判断过程与适用限制"],
                }
    return update(board, "studio_output_validator", details={"cards": len(cards), "questions": len(questions)},
                  cards=cards, questions=questions)
