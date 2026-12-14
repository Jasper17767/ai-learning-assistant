from collections import Counter, defaultdict
from .course_material import match_concepts
from .evidence_policy import POLICY_VERSION, evidence_kind, summarize_evidence

def graph(attempts, messages, activities, checkpoints, material):
    by_topic = defaultdict(list)
    concepts = {node["id"]: node for node in material["knowledge"]["nodes"]}
    for a in attempts:
        key = a.get("concept_id")
        if not key:
            matches = match_concepts(concepts.values(), a["topic"])
            if matches:
                source_keys = {(row["document_id"], row["chunk"]) for row in a.get("citations", [])}
                key = next((n["id"] for n in matches if any(
                    (ref["document_id"], ref["chunk"]) in source_keys for ref in n["sources"]
                )), None)
        by_topic[key if key in concepts else a["topic"]].append(a)
    assessments_by_concept = defaultdict(list)
    passed_concepts = set()
    for event in messages + activities:
        for assessment in event.get("observations", []):
            if assessment["concept_id"] in concepts:
                assessments_by_concept[assessment["concept_id"]].append({
                    **assessment, "created": event["created"], "event_id": event["id"], "origin": "dialogue",
                    "answer": event.get("question") or event.get("turn", {}).get("question") or assessment.get("quote", ""),
                })
    for row in checkpoints:
        assessment = row.get("assessment") or {}
        if "score" not in assessment:
            continue
        concept = row["question"].get("concept_id")
        if concept and assessment.get("status") == "passed":
            passed_concepts.add(concept)
        key = concept or row["topic"]
        if concept and concept not in concepts:
            continue
        assessments_by_concept[key].append({
            **assessment, "quote": row["answer"][:250], "citations": row["citations"],
            "created": row["created"], "event_id": row["id"], "origin": "checkpoint",
            "answer": row["answer"], "evidence_kind": evidence_kind(row["question"]),
        })
        for observed in row.get("observations", []):
            if observed["concept_id"] in concepts and observed["concept_id"] != concept:
                assessments_by_concept[observed["concept_id"]].append({
                    **observed, "created": row["created"], "event_id": row["id"], "origin": "checkpoint",
                    "answer": row["answer"],
                })
    counts = Counter(m.get("role", "peer") for m in messages if m["type"]=="解释式学习")
    counts.update(activity["turn"]["role"] for activity in activities
                  if activity["action"] == "block_help" and activity.get("turn", {}).get("mode") == "teach"
                  and activity["turn"].get("role"))
    events = attempts + messages + activities + checkpoints
    nodes = [{"id":0,"label":"学习者","type":"learner"}]
    edges = []
    topics = [*concepts, *sorted((by_topic.keys() | assessments_by_concept.keys()) - concepts.keys())]
    for i, key in enumerate(topics, 1):
        rows = by_topic[key]
        node = concepts.get(key)
        node_id = node["id"] if node else i
        label = node["label"] if node else key
        observations = sorted(assessments_by_concept[key], key=lambda item: item["event_id"])
        scored_attempts = [{**r, "event_id": r["id"], "origin": "exercise", "quote": r["answer"],
                            "evidence_kind": r.get("evidence_kind", "source_lookup" if r.get("grading") == "objective" else "explanation"),
                            "mastery_eligible": r.get("mastery_eligible", r.get("grading") == "formative")}
                           for r in rows if r.get("score") is not None]
        evidence_state = summarize_evidence([*scored_attempts, *observations])
        latest_assessment = evidence_state["assessment"]
        updated = (latest_assessment or {}).get("created")
        nodes.append({
            "id": node_id, "label": label, "type": "topic", "concept_id": node["id"] if node else None,
            **evidence_state,
            "concept_kind": node.get("kind", "concept") if node else "concept",
            "checkpoint_passed": key in passed_concepts,
            "updated_at": updated,
            "recommendation": (latest_assessment or {}).get("next_step") or material["advice"].get(key),
            "pending_assessments": [{"event_id": e["id"], "created": e["created"],
                "quote": (e.get("question") or e.get("turn", {}).get("question", ""))[:250], "status": "unavailable"}
                for e in messages + activities if any(t.get("concept_id") == key and t.get("status") == "unavailable"
                    for t in e.get("target_assessments", [])) or (not e.get("target_assessments")
                    and e.get("assessment_status") == "unavailable" and key in e.get("assessment_targets", []))][-5:],
        })
        edges.append({"from": 0, "to": node_id, "type": "practice", "attempts": len(rows), "updated_at": updated})
    preferences = {k: round(v / sum(counts.values()), 3) for k, v in counts.items()}
    topics_by_id = {node["id"]: node for node in nodes if node["type"] == "topic"}
    for node in topics_by_id.values():
        parents = [topics_by_id[edge["from"]] for edge in material["knowledge"]["edges"]
                   if edge["type"] == "prerequisite" and edge["to"] == node["id"] and edge["from"] in topics_by_id]
        node["prerequisite_gaps"] = [parent["id"] for parent in parents
                                     if parent["cognitive_state"] != "mastered"]
        node["readiness"] = "blocked" if node["prerequisite_gaps"] else "ready"
    behavior = {"attempts": len(attempts), "messages": len(messages), "activities": len(activities)}
    actions = Counter(activity["action"] for activity in activities)
    behavior.update(checkpoint_attempts=actions["checkpoint"],
                    checkpoint_reviews=actions["checkpoint_review"],
                    checkpoint_passed=len({row["block_id"] for row in checkpoints if row.get(
                        "unit_completed", row.get("assessment", {}).get("status") == "passed"
                    )}),
                    block_help=actions["block_help"])
    for key, label, values in (
        ("preferences", "学习偏好", preferences),
        ("behavior", "学习行为", behavior),
    ):
        nodes.append({"id": key, "label": label, "type": key, "observed": values})
        edges.append({"from": 0, "to": key, "type": "observed"})
    return {"policy_version": POLICY_VERSION, "version":max((e["id"] for e in events),default=0),"updated_at":max((e["created"] for e in events),default=None),
            "nodes": nodes, "edges": edges + material["knowledge"]["edges"],
            "preferences": preferences, "behavior": behavior}

def objective(refs, variant, concept=None):
    import re
    sources = [ref for ref in refs if not concept or match_concepts([concept], ref["snippet"])]
    if not sources:
        return None
    source=sources[0]
    lines=[s.strip() for s in re.split(r"(?<=[。！？.!?])\s*|\n+",source["snippet"]) if len(s.strip())>=16 and not s.lstrip().startswith("#")]
    if concept:
        lines = [line for line in lines if match_concepts([concept], line)]
    if not lines:
        return None
    excerpt=lines[{"A":0,"B":1,"C":2}.get(variant,0)%len(lines)][:240]
    correct={"A":0,"B":1,"C":2}.get(variant,0)
    opts=["课程资料明确否定这段话。","课程资料没有提供这段话。"]
    opts.insert(correct,"课程资料直接提供了这段话。")
    return {"evidence_kind": "source_lookup", "mastery_eligible": False,
            "stem":f"核对「{source['document']} · {source['section']}」：{excerpt}\n以上文字与该来源的关系是什么？（单选；仅核对来源，不计概念掌握度）",
            "options":opts,"key":correct}
