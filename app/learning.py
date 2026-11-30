from collections import Counter, defaultdict
from .course_material import match_concepts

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
        })
        for observed in row.get("observations", []):
            if observed["concept_id"] in concepts and observed["concept_id"] != concept:
                assessments_by_concept[observed["concept_id"]].append({
                    **observed, "created": row["created"], "event_id": row["id"], "origin": "checkpoint",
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
        scored_attempts = [r for r in rows if r.get("score") is not None and r.get("grading") in {"objective", "formative"}]
        evidence = sorted([*scored_attempts, *observations], key=lambda item: item.get("event_id", item.get("id", 0)))[-5:]
        updated = evidence[-1]["created"] if evidence else (rows[-1]["created"] if rows else None)
        latest_assessment = observations[-1] if observations else None
        weights = [2 if row.get("origin") == "checkpoint" else 1 for row in evidence]
        mastery = round(sum(row["score"] * weight for row, weight in zip(evidence, weights)) / sum(weights)) if weights else None
        nodes.append({
            "id": node_id, "label": label, "type": "topic", "concept_id": node["id"] if node else None,
            "mastery": mastery,
            "checkpoint_passed": key in passed_concepts,
            "evidence_count": len(evidence), "updated_at": updated,
            "recommendation": (latest_assessment or {}).get("next_step") or material["advice"].get(key),
            "assessment": latest_assessment,
        })
        edges.append({"from": 0, "to": node_id, "type": "practice", "attempts": len(rows), "updated_at": updated})
    preferences = {k: round(v / sum(counts.values()), 3) for k, v in counts.items()}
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
    return {"version":max((e["id"] for e in events),default=0),"updated_at":max((e["created"] for e in events),default=None),
            "nodes": nodes, "edges": edges + material["knowledge"]["edges"],
            "preferences": preferences, "behavior": behavior}

def objective(refs, variant):
    import re
    source=refs[0]
    lines=[s.strip() for s in re.split(r"(?<=[。！？.!?])\s*|\n+",source["snippet"]) if len(s.strip())>=16 and not s.lstrip().startswith("#")]
    if not lines:
        return None
    excerpt=lines[{"A":0,"B":1,"C":2}.get(variant,0)%len(lines)][:240]
    correct={"A":0,"B":1,"C":2}.get(variant,0)
    opts=["课程资料明确否定这段话。","课程资料没有提供这段话。"]
    opts.insert(correct,"课程资料直接提供了这段话。")
    return {"stem":f"核对「{source['document']} · {source['section']}」：{excerpt}\n以上文字与该来源的关系是什么？（单选）",
            "options":opts,"key":correct}
