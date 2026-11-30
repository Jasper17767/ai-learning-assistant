import hashlib
import re
from collections import Counter
from heapq import heappop, heappush
from typing import Literal

from pydantic import BaseModel, Field


class Concept(BaseModel):
    id: str = Field(min_length=1, max_length=40)
    label: str = Field(min_length=1, max_length=80)
    summary: str = Field(min_length=1, max_length=260)
    aliases: list[str] = Field(default_factory=list, max_length=5)
    sources: list[int] = Field(min_length=1, max_length=6)


class Relation(BaseModel):
    source: str
    target: str
    type: str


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
    concepts: list[Concept] = Field(min_length=1, max_length=16)
    relations: list[Relation] = Field(default_factory=list, max_length=40)


class Design(BaseModel):
    lessons: list[Lesson] = Field(min_length=1, max_length=8)
    advice: list[Advice] = Field(default_factory=list, max_length=5)


def normalized(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def concept_id(label):
    return "concept:" + hashlib.sha256(normalized(label).encode()).hexdigest()[:20]


def select_sources(chunks):
    # Keep material from across the document while bounding the model request.
    candidates = [i for i, chunk in enumerate(chunks, 1) if chunk["snippet"].strip()]
    if len(candidates) > 64:
        tables = [i for i in candidates if chunks[i-1]["snippet"].startswith("表 ")][:16]
        remaining = [i for i in candidates if i not in tables]
        slots = 64 - len(tables)
        stride = (len(remaining) - 1) / (slots - 1)
        candidates = sorted(set(tables + [remaining[round(i * stride)] for i in range(slots)]))
    return [{
        "id": i, "section": chunks[i-1]["section"][:180],
        "text": chunks[i-1]["snippet"][:520],
    } for i in candidates]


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
            raise ValueError("知识点重复")
        concepts[concept.id] = {
            "id": key, "type": "concept", "label": label, "summary": concept.summary,
            "aliases": list(dict.fromkeys(alias.strip()[:80] for alias in concept.aliases if alias.strip())),
            "sources": [{"document_id": doc_id, "chunk": i} for i in sorted(set(concept.sources))],
        }
    edges = []
    for relation in output.relations:
        if relation.type not in {"prerequisite", "contains", "related"} or relation.source == relation.target:
            raise ValueError("知识关系无效")
        source, target = concepts[relation.source]["id"], concepts[relation.target]["id"]
        if relation.type == "contains":
            edges.append({"from": target, "to": source, "type": "part_of"})
            continue
        edges.append({
            "from": source, "to": target, "type": relation.type,
        })
    prerequisite_order([node["id"] for node in concepts.values()], edges)

    return concepts, edges


def build_teaching_plan(output, doc_id, concepts, edges):
    lessons, plan_edges, covered = [], [], set()
    for i, lesson in enumerate(output.lessons, 1):
        node = {"id": f"lesson:{doc_id}:{i}", "type": "lesson", "document_id": doc_id,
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
    scored = [row for row in attempts if row.get("grading") == "objective" and row.get("score") is not None]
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
    for document in documents:
        material = document.get("material", {})
        if material.get("status") != "ready":
            continue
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
                    continue
            edges.append(edge)
            seen_edges.add(key)
        lessons.extend(material["plan"]["nodes"])
        plan_edges.extend(edge for edge in material["plan"]["edges"] if edge["type"] == "teaches")
        advice.update((entry["concept_id"], entry["action"]) for entry in material["advice"])
    return {"knowledge": {"nodes": list(nodes.values()), "edges": edges},
            "plan": sequence_lessons(lessons, plan_edges, edges), "advice": advice}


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
                try:
                    prerequisite_order(ids, [*dependencies, dependency])
                except ValueError:
                    continue
                dependencies.append(dependency)
    order = prerequisite_order(ids, dependencies)
    by_id = {lesson["id"]: lesson for lesson in lessons}
    sequence = [{"from": a, "to": b, "type": "sequence"} for a, b in zip(order, order[1:])]
    return {"nodes": [by_id[key] for key in order], "edges": plan_edges + sequence}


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
