import hashlib
import re
from collections import Counter
from heapq import heappop, heappush
from typing import Literal

from pydantic import BaseModel, Field
from .knowledge_quality import DEPENDENCIES, PARTS, SPECIALIZATIONS, QUALITY_VERSION, REFERENCE, vocabulary_key
from .source_content import knowledge_source


class Concept(BaseModel):
    id: str = Field(min_length=1, max_length=40)
    label: str = Field(min_length=1, max_length=80)
    summary: str = Field(min_length=1, max_length=260)
    aliases: list[str] = Field(default_factory=list, max_length=5)
    sources: list[int] = Field(min_length=1, max_length=64)
    kind: Literal["concept", "overview", "task", "implementation"] = "concept"


class Relation(BaseModel):
    source: str
    target: str
    type: str
    reason: str = Field(default="", max_length=400)
    sources: list[int] = Field(default_factory=list, max_length=64)


class Lesson(BaseModel):
    title: str = Field(min_length=1, max_length=100)
    stage: str = Field(min_length=1, max_length=40)
    minutes: int = Field(ge=1, le=240)
    concepts: list[str] = Field(min_length=1, max_length=16)
    objective: str = Field(min_length=1, max_length=200)
    hook: str = Field(min_length=1, max_length=200)
    activity: str = Field(min_length=1, max_length=240)
    checkpoint: str = Field(min_length=1, max_length=200)
    checkpoint_type: Literal["recall", "why", "application", "progress", "observation",
                             "code_explanation", "real_world", "exploration", "reflection"] | None = None
    exit_ticket: str = Field(min_length=1, max_length=200)


class Advice(BaseModel):
    concept: str
    action: str = Field(min_length=1, max_length=180)


class Knowledge(BaseModel):
    concepts: list[Concept] = Field(min_length=1, max_length=64)
    relations: list[Relation] = Field(default_factory=list, max_length=160)


class Design(BaseModel):
    lessons: list[Lesson] = Field(min_length=1, max_length=64)
    advice: list[Advice] = Field(default_factory=list, max_length=5)


def normalized(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def concept_id(label):
    return "concept:" + hashlib.sha256(normalized(label).encode()).hexdigest()[:20]


def select_sources(chunks):
    # Every teaching fragment is retained. The agent batches by context size,
    # not by the number of paragraphs in a Word document. IDs stay original.
    candidates = [i for i, chunk in enumerate(chunks, 1) if knowledge_source(chunk)]
    return [{
        "id": i, "section": chunks[i-1]["section"][:180],
        "text": chunks[i-1]["snippet"],
    } for i in candidates]


def source_batches(sources, budget=18000):
    """Bound each model context including JSON overhead; never silently drop text."""
    import json
    batches, batch, size = [], [], 0
    for source in sources:
        cost = len(json.dumps(source, ensure_ascii=False)) + 2
        if cost > budget:
            raise ValueError("单个资料片段超出处理预算，请按段拆分后重试")
        if batch and size + cost > budget:
            batches.append(batch)
            batch, size = [], 0
        batch.append(source)
        size += cost
    if batch:
        batches.append(batch)
    return batches


def prerequisite_order(ids, edges, priority=None):
    priority = priority or {key: index for index, key in enumerate(ids)}
    parents = {key: set() for key in ids}
    children = {key: set() for key in ids}
    for edge in edges:
        if edge["type"] == "prerequisite" and edge["from"] in parents and edge["to"] in parents:
            parents[edge["to"]].add(edge["from"])
            children[edge["from"]].add(edge["to"])
    available = []
    for key, dependencies in parents.items():
        if not dependencies:
            heappush(available, (priority[key], key))
    result = []
    while available:
        _, key = heappop(available)
        result.append(key)
        for child in children[key]:
            parents[child].remove(key)
            if not parents[child]:
                heappush(available, (priority[child], child))
    if len(result) != len(parents):
        raise ValueError("先修关系存在循环")
    return result


def build_knowledge(output, doc_id, sources):
    allowed = {source["id"] for source in sources}
    concepts = {}
    for concept in output.concepts:
        label = concept.label.strip()
        if not label or concept.id in concepts or not set(concept.sources) <= allowed:
            raise ValueError("知识点或来源无效")
        key = concept_id(label)
        if any(node["id"] == key for node in concepts.values()):
            raise ValueError("知识点重复：" + label)
        concepts[concept.id] = {
            "id": key, "type": "concept", "label": label, "summary": concept.summary,
            "kind": concept.kind,
            "aliases": list(dict.fromkeys(alias.strip()[:80] for alias in concept.aliases if alias.strip())),
            "sources": [{"document_id": doc_id, "chunk": i} for i in sorted(set(concept.sources))],
        }
    edges = []
    for relation in output.relations:
        if not set(relation.sources) <= allowed:
            raise ValueError("关系引用的来源无效")
        if relation.type not in {"prerequisite", "contains", "is_a", "related"} or relation.source == relation.target:
            raise ValueError("知识关系无效")
        source, target = concepts[relation.source]["id"], concepts[relation.target]["id"]
        if relation.type == "contains":
            edges.append({"from": target, "to": source, "type": "part_of", "reason": relation.reason,
                          "sources": [{"document_id": doc_id, "chunk": index} for index in relation.sources]})
            continue
        if relation.type == "is_a":
            edges.append({"from": source, "to": target, "type": "is_a", "reason": relation.reason,
                          "sources": [{"document_id": doc_id, "chunk": index} for index in relation.sources]})
            continue
        edges.append({
            "from": source, "to": target, "type": relation.type,
            "reason": relation.reason,
            "sources": [{"document_id": doc_id, "chunk": index} for index in relation.sources],
        })
    prerequisite_order([node["id"] for node in concepts.values()], edges)

    return concepts, edges


def build_teaching_plan(output, doc_id, concepts, edges, complete=False):
    lessons, plan_edges, covered = [], [], set()
    drafts = list(output.lessons)
    if complete:
        assigned = {key for lesson in drafts for key in lesson.concepts}
        for key, concept in concepts.items():
            if key in assigned:
                continue
            label = concept["label"][:60]
            drafts.append(Lesson(title=label, stage="原文基础补充", minutes=15, concepts=[key],
                objective=f"根据原文解释{label}的含义与适用条件", hook=f"你能用自己的话解释{label}吗？",
                activity=f"阅读{label}的引用片段，写出定义、适用条件与一个例子；原文未说明的部分标注为待核对。",
                checkpoint=f"解释{label}并引用原文依据，说明你仍不确定的一点。", checkpoint_type="why",
                exit_ticket=f"总结{label}与相邻知识的区别。"))
    for i, lesson in enumerate(drafts, 1):
        node = {"id": f"lesson:{doc_id}:{i}", "type": "lesson", "document_id": doc_id,
                "origin": "source_grounded_supplement" if i > len(output.lessons) else "model",
                **lesson.model_dump(exclude={"concepts"})}
        for concept in dict.fromkeys(lesson.concepts):
            covered.add(concept)
            plan_edges.append({"from": node["id"], "to": concepts[concept]["id"], "type": "teaches"})
        lessons.append(node)
    if covered != set(concepts):
        raise ValueError("教案未覆盖全部知识点")
    advice = [{"concept_id": concepts[entry.concept]["id"], "action": entry.action} for entry in output.advice]
    return {"knowledge": {"nodes": list(concepts.values()), "edges": edges},
            "plan": sequence_lessons(lessons, plan_edges, edges), "advice": advice}


def learner_signals(attempts, messages, activities, knowledge):
    scored = [row for row in attempts if row.get("mastery_eligible") is True and row.get("score") is not None]
    roles = Counter(row.get("role", "peer") for row in messages if row["type"] == "解释式学习")
    actions = Counter(row["action"] for row in activities)
    by_id = {node["id"]: node["label"] for node in knowledge["nodes"]}
    return {
        "practice_count": len(attempts), "scored_count": len(scored), "message_count": len(messages),
        "observed_roles": {role: roles[role] for role in ("peer", "tutee", "challenger", "control") if roles[role]},
        "activity_counts": dict(actions),
        "recent_scores": [
            {"concept": by_id.get(row.get("concept_id")), "score": row["score"]} for row in scored[-12:]
        ],
    }


def course_material(documents):
    nodes, lessons, advice = {}, [], {}
    edges, plan_edges = [], []
    seen_edges = set()
    quality = {"version": QUALITY_VERSION, "status": "validated", "gaps": [], "corrections": [],
               "unresolved_issues": [], "documents": []}
    for document in documents:
        material = document.get("material", {})
        if material.get("status") != "ready":
            if material.get("status") == "failed":
                quality["status"] = "needs_review"
                quality["unresolved_issues"].append({"type":"generation_failed",
                    "document_id":document.get("id"),"action":"图谱生成失败，请重试并核对智能体轨迹；未发布学习计划。"})
            continue
        report = material["knowledge"].get("quality", {})
        quality["gaps"].extend(report.get("gaps", []))
        quality["corrections"].extend(report.get("corrections", []))
        quality["unresolved_issues"].extend(report.get("unresolved_issues", []))
        quality["documents"].append({**report, "document_id": document.get("id"), "name": document.get("name", "")})
        if report.get("status") == "needs_review":
            quality["status"] = "needs_review"
        if (report.get("version") or 0) < QUALITY_VERSION:
            version = "v" + str(report["version"]) if report.get("version") else "未记录版本"
            name = document.get("name") or "资料 #" + str(document.get("id"))
            quality["corrections"].append(f"资料《{name}》的校验规则为{version}，尚未按当前规则v{QUALITY_VERSION}复核；不表示新图谱生成失败")
        for node in material["knowledge"]["nodes"]:
            if node["id"] in nodes:
                existing = nodes[node["id"]]
                existing["aliases"] = list(dict.fromkeys(existing["aliases"] + node["aliases"]))
                existing["sources"].extend(node["sources"])
            else:
                nodes[node["id"]] = {**node, "sources": list(node["sources"])}
        for edge in material["knowledge"]["edges"]:
            key = (edge["from"], edge["to"], edge["type"])
            if key in seen_edges:
                continue
            if edge["type"] == "prerequisite":
                try:
                    prerequisite_order(list(nodes), [*edges, edge])
                except ValueError:
                    quality["status"] = "needs_review"
                    quality["corrections"].append("跨文档先修关系发生冲突，暂停发布学习计划，请重新构建并核对")
                    continue
            edges.append(edge)
            seen_edges.add(key)
        lessons.extend(material["plan"]["nodes"])
        plan_edges.extend(edge for edge in material["plan"]["edges"] if edge["type"] == "teaches")
        advice.update((entry["concept_id"], entry["action"]) for entry in material["advice"])
    covered_labels = {normalized(node["label"]) for node in nodes.values()}
    canonical = {vocabulary_key(node["label"]): node for node in nodes.values() if vocabulary_key(node["label"])}
    project_first = any(r.get("project_first") for r in quality["documents"])
    for before, after in ([] if project_first else sorted(DEPENDENCIES | PARTS | SPECIALIZATIONS)):
        if before not in canonical or after not in canonical:
            continue
        source, target = canonical[before], canonical[after]
        kind = ("part_of" if (before, after) in PARTS else
                "is_a" if (before, after) in SPECIALIZATIONS else "prerequisite")
        identity = source["id"], target["id"], kind
        if identity in seen_edges:
            continue
        edge = {"from": source["id"], "to": target["id"], "type": kind,
                "reason": "跨资料课程本体约束；" + REFERENCE,
                "sources": source["sources"] + target["sources"]}
        try:
            prerequisite_order(list(nodes), [*edges, edge])
        except ValueError:
            quality["status"] = "needs_review"
            quality["corrections"].append("跨资料课程本体与已有先修关系冲突，请重新构建")
            continue
        edges.append(edge)
        seen_edges.add(identity)
    quality["gaps"] = [gap for gap in quality["gaps"] if normalized(gap["concept"]) not in covered_labels]
    if quality["gaps"]:
        quality["status"] = "needs_material"
    elif quality["unresolved_issues"]:
        quality["status"] = "needs_review"
    try:
        plan = sequence_lessons(lessons, plan_edges, edges)
    except (ValueError, KeyError):
        quality["status"] = "needs_review"
        quality["corrections"].append("教案分组与概念依赖冲突，请重新构建教案")
        plan = {"nodes": [], "edges": []}
    if quality["gaps"] or quality["status"] == "needs_review":
        plan = {"nodes": [], "edges": []}
    elif quality["status"] == "validated":
        legacy_count = sum((report.get("version") or 0) < QUALITY_VERSION for report in quality["documents"])
        if legacy_count:
            quality["status"] = "mixed_versions" if legacy_count < len(quality["documents"]) else "legacy"
    if quality["status"] == "validated" and any(r.get("status") == "provisional" for r in quality["documents"]):
        quality["status"] = "provisional"
    return {"knowledge": {"nodes": list(nodes.values()), "edges": edges, "quality": quality},
            "plan": plan, "advice": advice}


def sequence_lessons(lessons, plan_edges, knowledge_edges):
    # Keep each lesson's attachment to original concepts and sequence the lesson
    # that first teaches a prerequisite before lessons that depend on it.
    first_lesson, concepts_by_lesson = {}, {}
    for edge in plan_edges:
        first_lesson.setdefault(edge["to"], edge["from"])
        concepts_by_lesson.setdefault(edge["from"], set()).add(edge["to"])
    ids = [lesson["id"] for lesson in lessons]
    dependencies = []
    for edge in knowledge_edges:
        if edge["type"] != "prerequisite":
            continue
        before = first_lesson[edge["from"]]
        for after, taught in concepts_by_lesson.items():
            if edge["to"] in taught and edge["from"] not in taught and before != after:
                dependency = {"from": before, "to": after, "type": "prerequisite"}
                prerequisite_order(ids, [*dependencies, dependency])
                dependencies.append(dependency)
    order = prerequisite_order(ids, dependencies)
    by_id = {lesson["id"]: lesson for lesson in lessons}
    sequence = [{"from": a, "to": b, "type": "sequence"} for a, b in zip(order, order[1:])]
    return {"nodes": [by_id[key] for key in order], "edges": plan_edges + dependencies + sequence}


def match_concepts(nodes, query):
    query = normalized(query)
    ranked = []
    for node in nodes:
        names = {normalized(name) for name in [node["label"], *node.get("aliases", [])]}
        matches = [name for name in names if len(name) >= 2 and (
            (re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", query, re.ASCII) if name.isascii() else name in query)
        )]
        if matches:
            ranked.append((max((name == query, len(name)) for name in matches), node))
    return [node for _, node in sorted(ranked, key=lambda pair: pair[0], reverse=True)]
