"""Select grounded graph relationships for teaching and assessment."""

from .course_material import normalized


def related_topics(knowledge, anchors):
    anchors = set(anchors)
    nodes = {node["id"]: node for node in knowledge["nodes"]}
    labels = {"prerequisite": "先修", "part_of": "组成关系", "is_a": "类型关系", "related": "相关"}
    links = {}
    for edge in knowledge["edges"]:
        left, right, kind = edge["from"], edge["to"], edge["type"]
        if kind not in labels or left not in nodes or right not in nodes:
            continue
        if right in anchors and left not in anchors:
            current, related = right, left
        elif kind != "prerequisite" and left in anchors and right not in anchors:
            current, related = left, right
        else:
            continue
        key = current, related
        if key not in links or kind == "prerequisite":
            links[key] = (nodes[current], nodes[related], labels[kind])
    return list(links.values())


def concept_sources(concept, documents, eligible):
    refs = []
    for ref in concept["sources"]:
        doc = documents.get(ref["document_id"])
        index = ref["chunk"]
        if doc and 0 < index <= len(doc["chunks"]):
            part = doc["chunks"][index - 1]
            item = {**ref, "document": doc["name"], "section": part["section"], "snippet": part["snippet"]}
            if eligible(item):
                refs.append(item)
    return refs


def review_links(knowledge, documents, block, profile, eligible):
    topics = {node["concept_id"]: node for node in profile["nodes"] if node.get("concept_id")}
    primary = {q["concept_id"]: q["evidence"] for q in block["questions"]
               if q.get("concept_id") and q["evidence"] and not q.get("related_to")}
    seen, reviews = set(), []
    for current, neighbor, relation in sorted(related_topics(knowledge, primary), key=lambda item: (
        item[2] != "先修", (topics.get(item[1]["id"], {}).get("mastery") or 0), item[1]["id"]
    )):
        state = topics.get(neighbor["id"], {})
        score = state.get("mastery")
        recent = state.get("assessment") or {}
        if neighbor["id"] in seen or score is None or (score >= 80 and recent.get("score", 100) >= 70):
            continue
        anchor_ref = primary[current["id"]]
        refs = [ref for ref in concept_sources(neighbor, documents, eligible)
                if ref != anchor_ref or normalized(neighbor["label"]) in normalized(ref["snippet"])]
        if not refs:
            continue
        refs.sort(key=lambda ref: (ref == anchor_ref, normalized(neighbor["label"]) not in normalized(ref["snippet"])))
        seen.add(neighbor["id"])
        reviews.append({"key": "review:" + neighbor["id"], "concept_id": neighbor["id"],
                        "topic": neighbor["label"], "related_to": current["id"], "current_topic": current["label"],
                        "relation": relation, "mastery": score, "latest_score": recent.get("score"),
                        "checkpoint_passed": bool(state.get("checkpoint_passed")),
                        "evidence": refs[0], "current_evidence": anchor_ref})
    return reviews[:2]
