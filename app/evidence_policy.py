"""Transparent formative evidence rules; scores are not mastery probabilities."""
import re
import time

POLICY_VERSION = 2
WINDOW_DAYS = 30
VALID_KINDS = {"explanation", "application", "transfer", "misconception", "code_reasoning"}


def evidence_kind(question):
    kind = question.get("evidence_kind") or question.get("task_type") or question.get("level")
    return "transfer" if kind in {"transfer", "apply", "application", "real_world"} else "explanation"


def summarize_evidence(records, now=None):
    now = time.time() if now is None else now
    audit, seen_events, seen_answers = [], set(), set()
    for row in sorted(records, key=lambda r: (r.get("created", 0), r.get("event_id", r.get("id", 0)))):
        entry = dict(row)
        kind = entry.get("evidence_kind", "explanation")
        entry["evidence_kind"] = kind
        score = entry.get("score")
        event = entry.get("event_id", entry.get("id"))
        event_key = (entry.get("origin"), event)
        # Normalized student expression, not an LLM-selected excerpt, identifies repeats.
        answer = re.sub(r"\s+|[，。！？,.!?；;]", "", entry.get("answer") or entry.get("quote", "")).casefold()
        reason = None
        if entry.get("mastery_eligible") is False or kind not in VALID_KINDS:
            reason = "not_concept_evidence"
        elif not isinstance(score, (int, float)) or isinstance(score, bool) or not 0 <= score <= 100:
            reason = "unscored"
        elif now - entry.get("created", 0) > WINDOW_DAYS * 86400:
            reason = "stale"
        elif entry.get("created", 0) > now + 300:
            reason = "future_timestamp"
        elif event_key in seen_events or (answer and answer in seen_answers):
            reason = "duplicate"
        else:
            seen_events.add(event_key)
            if answer:
                seen_answers.add(answer)
        entry.update(accepted=reason is None, exclusion_reason=reason)
        audit.append(entry)
    accepted = [r for r in audit if r["accepted"]][-5:]
    retained = {id(r) for r in accepted}
    for row in audit:
        if row["accepted"] and id(row) not in retained:
            row.update(accepted=False, exclusion_reason="outside_recent_window")
    if not accepted:
        return {"mastery": None, "cognitive_state": "unassessed", "evidence_count": 0,
                "evidence_strength": "none", "evidence_conflict": False, "assessment": None,
                "evidence_history": audit[-30:], "evidence_policy_version": POLICY_VERSION}
    weights = [(2 if r.get("origin") == "checkpoint" else 1) *
               2 ** (-max(0, now-r["created"])/(14*86400)) for r in accepted]
    score = round(sum(r["score"] * w for r, w in zip(accepted, weights)) / sum(weights))
    # A later improvement needs fresh application/transfer evidence to resolve a past error.
    last_low = max((i for i, r in enumerate(accepted) if r["score"] < 50), default=-1)
    later_successes = [r for r in accepted[last_low+1:] if r["score"] >= 75]
    conflict = (last_low >= 0 and any(r["score"] >= 75 for r in accepted) and
                not (len(later_successes) >= 2 and any(r["evidence_kind"] in {"application", "transfer", "code_reasoning"}
                                                      for r in later_successes)))
    diverse = len({r["evidence_kind"] for r in accepted}) >= 2
    demonstrated = any(r["evidence_kind"] in {"application", "transfer", "code_reasoning"} and r["score"] >= 75
                       for r in accepted)
    sufficient = len(accepted) >= 2 and demonstrated and not conflict
    state = ("needs_review" if accepted[-1]["score"] < 50 or conflict else
             "mastered" if score >= 75 and sufficient else
             "developing" if score >= 50 else "needs_review")
    return {"mastery": score, "cognitive_state": state, "evidence_count": len(accepted),
            "evidence_strength": "conflicted" if conflict else "supported" if sufficient and diverse else "limited",
            "evidence_conflict": conflict, "assessment": accepted[-1], "evidence_history": audit[-30:],
            "evidence_policy_version": POLICY_VERSION}
