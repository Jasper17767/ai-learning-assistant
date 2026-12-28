"""Choose one teaching move from the learner's request and observed evidence."""
import re


def intent_of(text, inferred="answer"):
    text = text.strip()
    for name, pattern in (
        ("debug", r"报错|运行不了|异常信息|Traceback|Error:"),
        ("slow", r"慢一点|太快|跟不上|看不懂|听不懂|没听懂|没明白|不理解|不知道|不懂"),
        ("example", r"举.{0,3}例|举例|打个比方|换个说法"),
        ("question", r"是什么|什么意思|为什么|怎么理解|什么是|^(请|能否|能不能|可以)解释|有何区别"),
        ("review", r"回顾|复习|再讲一遍"),
        ("practice", r"想试试|想动手|给我一道|来道题|想写代码"),
        ("advance", r"^(下一步|继续|跳过|我懂了|下一个)[。！!？?]*$"),
    ):
        if re.search(pattern, text, re.I):
            return name
    return inferred


def decide(run, section, text, progress, history, intent):
    state = next(s for s in progress if s["id"] == section["id"])
    nodes = {n["id"]: n for n in run["material"]["knowledge"]["nodes"]}
    ids = section["concept_ids"]
    profile = run.get("intake", {})
    seen = run.get("introduced", {}).get(section["id"], [])
    checks = set(state.get("verified_ids", []))
    weak = [a for a in state["abilities"] if a["score"] is not None and a["score"] < 60]
    missing = [a for a in state["abilities"] if a["score"] is None]
    focus = next((k for k in ids if nodes[k]["label"] in text), None) if intent != "answer" else None
    focus = focus or next((a["concept_id"] for a in weak), None)
    focus = focus or next((k for k in ids if k not in checks), None)
    focus = focus or next((a["concept_id"] for a in missing), ids[0])
    known = any(p["concept_id"] == focus and (p.get("prior_score") or 0) >= 75 for p in run["priors"])
    observed = [a for a in state["abilities"] if a["concept_id"] == focus and a["score"] is not None]
    first = focus not in seen and not observed
    if intent in ("question", "slow", "example"):
        action, purpose = "explain", "先直接解答学生原问题，用一个熟悉的例子补足最小前提。只问一个理解问题，不考核、不切换话题。"
    elif intent == "debug":
        action, purpose = "debug", "结合现有文件定位首个错误，缺少错误信息先索取复现信息。"
    elif intent == "review" or (weak and run.get("action") != "review"):
        action, purpose = "review", "用对比例子纠正一个具体误解，让学生解释差异。"
    elif state["eligible"]:
        action, purpose = "review", "总结已完成的产出，说明它对后续阶段的用途，不再提问。"
    elif first and not known and profile.get("pace") != "先尝试再讲解":
        action, purpose = "explain", "沿用学生的说法，先说明眼前遇到的困难，再用具体样例介绍一个概念，请学生观察一个现象。"
    elif section["programming"] and intent == "practice" and not state["requirements"]["project_tasks"]:
        action, purpose = "code", "安排一处与当前目标直接相关的代码修改，说明如何观察效果。"
    elif focus not in checks:
        action, purpose = "verify", "给出一个能迁移到新样本的小实践，请学生说明预测和依据。只验证焦点概念。"
    elif section["programming"] and not state["requirements"]["project_tasks"]:
        action, purpose = "code", "根据实际任务状态安排修改、提交检查或解释当前代码，勿重复已完成工作。"
    else:
        action, purpose = "verify", "通过一个小实验或反例补齐尚缺的能力证据，不重复上题。"
    node = nodes[focus]
    return {"intent": intent, "action": action, "purpose": purpose, "focus": focus, "concept": node["label"],
            "need": node.get("need") or section["objective"], "profile": profile,
            "previous": history[-1] if history else run.get("opening", ""), "already_introduced": seen,
            "gaps": [a["label"] for a in missing + weak if a["concept_id"] == focus],
            "defer": [nodes[k]["label"] for k in ids if k != focus and k not in seen and nodes[k]["label"] not in text]}


def check_reply(data, move, sources, text):
    content = data["content"]
    if data["action"] != move["action"] or len(re.findall("[？?]", content)) > 1:
        return "动作必须匹配决策，一次最多问一个问题"
    if move["action"] != "verify" and re.search(r"进入验证|现在验证|验证一下|开始考核", content):
        return "当前不进行验证"
    if move["action"] == "verify" and not re.search(r"[？?]|请|试着|尝试", content):
        return "验证需要可回答的实践问题"
    if any(word in content and word not in move["concept"] for word in move["defer"]):
        return "暂缓引入后续知识"
    if move["action"] == "explain" and not move["already_introduced"] and move["profile"].get("pace") == "分步引导":
        if re.search(r"[A-Za-z_]\w*\.[A-Za-z_]\w*|[A-Za-z_]\w*\([^)]*\)|\[[A-Z]\s*,", content) and not re.search(r"[A-Za-z_]\w*\.[A-Za-z_]\w*|[A-Za-z_]\w*\([^)]*\)|代码|接口|函数", text):
            return "先从可观察的例子解释，不得直接进入框架或维度"
    if move["action"] == "explain" and not data["citations"] and "资料不足" not in content:
        return "给出讲解的真实来源，缺少支持时明确说明资料不足"
    if any(i < 1 or i > len(sources) for i in data["citations"]):
        return "来源编号不存在"
    if any(int(i) not in data["citations"] for i in re.findall(r"\[(\d+)\]", content)):
        return "正文引用未列入来源"
    return ""
