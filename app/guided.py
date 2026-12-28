"""Course-backed learning blocks and their public state."""

import hashlib
import ast
import json
import re
from itertools import groupby

from .course_material import course_material, match_concepts, normalized
from .course_material import prerequisite_order
from .source_content import source_role

CHUNK_SIZE = 900
CHUNK_STEP = 780
CONTENT_REVIEW_VERSION = 2
DOCX_CHAPTER = re.compile(r"^第\s*[0-9０-９零〇一二两三四五六七八九十百千]+\s*章\s*")
TABLE_SUFFIX = re.compile(r" · 表 \d+$")
FRONT_MATTER = re.compile(
    r"^(?:封面|扉页|版权(?:声明|信息|页)?|(?:课程|内容)?目录|目次|前言|序言|引言|序|"
    r"(?:课程|教程|阅读|使用)(?:简介|概览|导读|说明)|"
    r"(?:课程|教学|学习|本课|本章)目标|(?:学习|教学|课程)(?:路线(?:图)?|路径)|"
    r"前置(?:知识)?(?:要求)?|先修(?:要求|知识)|适合人群|参考文献|致谢|资料身份与范围|来源索引|"
    r"(?:本章|本节|项目[一二三四五六七八九十\d]*|课程|章节)?(?:小结|总结|回顾)|"
    r"进阶方向|拓展方向|后续学习建议|学习建议|完整代码(?:汇总)?|代码汇总|"
    r"table of contents|contents|preface|learning objectives|prerequisites|copyright)(?:$|\s|[:：—–-])",
    re.IGNORECASE,
)
METADATA_ROW = re.compile(
    r"^(?:教程属性|课程属性|适[合用](?:人群|对象)|学习对象|(?:课程|教程|文档)(?:名称|作者|版本)|"
    r"核心框架|预[计期](?:学习)?时长|(?:学习|课程|教学)目标|难度等级|版权(?:信息)?|"
    r"出版日期|作者|编者|版本|ISBN|author|copyright)\s*[:：|]", re.IGNORECASE,
)
CODE_EXAMPLE = re.compile(
    r"^(?:\$\s+|(?:python(?:3)?|pip(?:3)?|conda|npm)\s+)\S|"
    r"^(?:return|yield|assert|def|class|import|from)\s+\S|^[\w.\[\]]+\s*(?:=|\+=)\s*\S|^[\w.]+\([^)]*\)\s*$"
)
PROGRAMMING = re.compile(
    r"```(?:\w+)?\s|\b(?:def|class|import|from)\s+\w+|\b(?:print|range|torch\.\w+)\s*\(|"
    r"\b(?:pip|conda)\s+install\b|编程|编写.{0,12}(?:代码|函数|程序)|代码|伪代码|"
    r"实现.{0,12}(?:函数|算法|模型)|安装.{0,12}(?:python|pytorch)|coding|programming", re.IGNORECASE,
)


def front_matter(title):
    if source_role(title) in {"metadata", "reference", "assessment"}:
        return True
    title = normalized(TABLE_SUFFIX.sub("", title)).strip("#* ")
    title = DOCX_CHAPTER.sub("", title)
    title = re.sub(r"^\d+(?:\.\d+)*[.、]?\s+", "", title)
    return bool(FRONT_MATTER.match(title))


def has_learning_content(ref, is_heading_fragment):
    """A checkpoint needs an explanation, an example, or instructional data."""
    if front_matter(ref["section"]):
        return False
    lines = [line.strip() for line in checkpoint_body(ref).splitlines() if line.strip()]
    if not lines or front_matter(lines[0]):
        return False
    if CODE_EXAMPLE.match(lines[0]) or lines[0].startswith('```'):
        return code_operation(ref) is not None
    table_rows = [line.strip("| ") for line in lines if "|" in line and not re.fullmatch(r"[| :\-]+", line)]
    if table_rows:
        non_metadata = [line for line in table_rows if not METADATA_ROW.match(line)]
        if len(non_metadata) >= 2 and len(non_metadata) == len(table_rows):
            return True
    for line in lines:
        if METADATA_ROW.match(line) or "|" in line:
            continue
        if CODE_EXAMPLE.match(line):
            continue
        if is_heading_fragment(line):
            continue
        if re.search(r"[。！；]|[.!;](?:\s|$)|是指|由.{1,80}(?:组成|构成)|用于|先.{2,80}再", line):
            return True
        if re.search(r"[，,：:]", line) and re.search(
            r"是指|用于|通过|表示|例如|可以|需要|取决于|定义|导致|取出|返回|先.+再|\b(?:is|means|returns|because)\b", line,
            re.IGNORECASE,
        ):
            return True
    return False


def code_operation(ref):
    """Require complete Python context and a specific operation, not an import."""
    body = checkpoint_body(ref)
    body = re.sub(r"^```[^\n]*\n|\n```\s*$", "", body.strip())
    try:
        tree = ast.parse(body)
    except (SyntaxError, ValueError):
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.Return, ast.Expr)):
            value = getattr(node, 'value', None)
            if value is not None and any(isinstance(child, (ast.Call, ast.BinOp, ast.Subscript, ast.Compare))
                                         for child in ast.walk(value)):
                return ast.get_source_segment(body, node)
    return None


def valid_checkpoint_prompt(prompt, evidence):
    """Shared publication gate for model questions and saved questions."""
    ref = {'section': '', 'snippet': evidence}
    if CODE_EXAMPLE.match(evidence.lstrip()) or evidence.lstrip().startswith('```'):
        operation = code_operation(ref)
        if not operation or not any(name in prompt for name in re.findall(r'\b[A-Za-z_]\w*\b', operation)
                                    if name not in {'return', 'print', 'None', 'True', 'False'}):
            return False
    return bool(evidence.strip() and not re.search(
        r"一个要点|任意(?:一点|一处|一个)|引用一句|选一个概念|解释一行代码|"
        r"解释一处关键操作|请选出片段|如果要用「|选择.{0,12}(?:进阶|学习)方向|更缺.{0,30}还是|带着.{0,8}信心", prompt))


def reading_groups(documents, source_keys):
    for document in documents:
        doc_id = document["id"]
        selected = {number for source_doc, number in source_keys if source_doc == doc_id}
        if not selected:
            continue

        is_docx = document["name"].lower().endswith(".docx")

        indexed = []
        current_chapter = None
        previous_title = None
        for number, part in enumerate(document["chunks"], 1):
            title = TABLE_SUFFIX.sub("", part["section"]) if is_docx else part["section"]
            if is_docx and title != previous_title and DOCX_CHAPTER.match(title):
                current_chapter = number
            indexed.append((current_chapter, title, number, part))
            previous_title = title
        for (_, title), group in groupby(indexed, key=lambda part: part[:2]):
            parts = [(number, part) for _, _, number, part in group]
            if any(number in selected for number, _ in parts):
                yield document, is_docx, title, parts


def reading_sections(documents, source_keys):
    """Recover the referenced sections in document order from stored chunks."""
    sections = []
    for document, is_docx, title, parts in reading_groups(documents, source_keys):

        text = []
        previous = None
        for _, part in parts:
            snippet = part["snippet"]
            overlap = part.get("overlap")
            if overlap is None:
                # Older uploads stored only the overlapping retrieval text.
                tail = previous["snippet"][CHUNK_STEP:] if previous and previous["section"] == part["section"] else ""
                overlap = len(tail) if snippet.startswith(tail) else 0
            if overlap:
                text.append(snippet[overlap:])
            else:
                prefix = part.get("reading_prefix", "\n" if is_docx else "\n\n")
                text.append((prefix if previous else prefix.lstrip("\n")) + snippet)
            previous = part

        sections.append({"document_id": document["id"], "document": document["name"],
                         "section": title, "text": "".join(text), "first_chunk": parts[0][0],
                         "last_chunk": parts[-1][0]})
    return sections


CHECKPOINT_LABELS = {
    "recall": "概念 · 事实回顾", "why": "概念 · 如何／为什么", "application": "概念 · 知识应用",
    "progress": "实践 · 进度检查", "observation": "实践 · 观察描述", "code_explanation": "实践 · 代码补全与解释",
    "real_world": "高阶 · 现实应用", "exploration": "高阶 · 探索", "reflection": "高阶 · 反思",
}


def checkpoint_body(ref):
    lines = ref["snippet"].strip().splitlines()
    if lines and normalized(lines[0].lstrip("# ").strip("*")) == normalized(ref["section"]):
        lines.pop(0)
    return "\n".join(lines)


def question_slot(question):
    ref = question.get("evidence")
    return question.get("concept_id") or (f"source:{ref['document_id']}:{ref['chunk']}" if ref else "reading")


def personalize_checkpoint(block, concepts, learner_topics, body_refs, chapter_labels, history, authored, reviews, sources):
    candidates = [concepts[key] for key in block.get("concept_ids", [])]
    if not candidates:
        citation_keys = body_refs.keys()
        candidates = [
            concept for concept in match_concepts(concepts.values(), block["title"])
            if any((ref["document_id"], ref["chunk"]) in citation_keys for ref in concept["sources"])
        ]

    def priority(concept):
        mastery = learner_topics.get(concept["id"], {}).get("mastery")
        if mastery is None:
            return (1, 0)
        return (0 if mastery < 70 else 2, mastery)

    questions = []
    for concept in sorted(candidates, key=priority):
        if normalized(concept["label"]) in chapter_labels:
            continue
        for ref in concept["sources"]:
            key = (ref["document_id"], ref["chunk"])
            if key in body_refs and match_concepts([concept], checkpoint_body(body_refs[key])):
                questions.append(checkpoint_question(block, concept, learner_topics, body_refs[key]))
                break
        else:
            evidence = next((ref for ref in body_refs.values()
                             if match_concepts([concept], checkpoint_body(ref))), None)
            if evidence:
                questions.append(checkpoint_question(block, concept, learner_topics, evidence))
    covered = {(item["evidence"]["document_id"], TABLE_SUFFIX.sub("", item["evidence"]["section"]))
               for item in questions}
    for ref in body_refs.values():
        key = (ref["document_id"], TABLE_SUFFIX.sub("", ref["section"]))
        if key not in covered:
            questions.append(checkpoint_question(block, None, learner_topics, ref))
            covered.add(key)
    if not any(item["concept_id"] for item in questions) and len(body_refs) > 1:
        used = {normalized(item["evidence"]["snippet"]) for item in questions}
        distinct = [ref for ref in body_refs.values() if normalized(ref["snippet"]) not in used
                    and not CODE_EXAMPLE.match(checkpoint_body(ref).lstrip())]
        for ref in distinct[:1]:
            questions.append(checkpoint_question(block, None, learner_topics, ref))
    if not questions:
        questions.append(checkpoint_question(block, None, learner_topics, None))

    latest = {}
    for attempt in history:
        saved = attempt.get("question", {})
        ref = saved.get("evidence")
        if not ref or saved.get("kind") == "code":
            continue
        if (ref == body_refs.get((ref["document_id"], ref["chunk"]))
                and valid_checkpoint_prompt(saved.get('prompt', ''), ref['snippet'])):
            latest[saved.get("concept_id") or (ref["document_id"], ref["chunk"])] = attempt

    block["questions"] = []
    for question in questions:
        ref = question["evidence"]
        attempt = latest.get(question["concept_id"] or (
            (ref["document_id"], ref["chunk"]) if ref else None
        ))
        if attempt:
            question = attempt["question"]
        elif alternate := authored.get(question_slot(question)):
            if ref == alternate["evidence"]:
                question = {**question, "id": alternate["id"], "prompt": alternate["prompt"],
                            "reason": alternate["reason"], "task_type": alternate["kind"]}
        block["questions"].append({**question, "last_attempt": attempt, "discussion_id": question_slot(question)})

    question = next((item for item in block["questions"] if not passed(item["last_attempt"])), block["questions"][0])
    question = {key: value for key, value in question.items() if key not in {"last_attempt", "discussion_id"}}
    review_attempts = {attempt["question"]["id"]: attempt for attempt in history if attempt.get("question", {}).get("related_to")}
    for review in reviews.values():
        ref, current_ref = review["evidence"], review["current_evidence"]
        if sources.get((ref["document_id"], ref["chunk"])) != ref or current_ref not in body_refs.values():
            continue
        block["questions"].append({
            **{key: review[key] for key in ("id", "concept_id", "topic", "prompt", "evidence", "related_to",
                                          "current_topic", "current_evidence", "relation")},
            "level": "review", "reason": "关联巩固 · " + review["relation"], "task_type": review["kind"],
            "discussion_id": review["key"], "last_attempt": review_attempts.get(review["id"]),
        })
    refs = {key: body_refs[key] for ref in block["citations"]
            if (key := (ref["document_id"], ref["chunk"])) in body_refs}
    if question.get("evidence"):
        ref = question["evidence"]
        refs = {(ref["document_id"], ref["chunk"]): ref, **refs}
    if not refs:
        refs = body_refs
    block.update(
        checkpoint=question["prompt"], question_type=question["reason"].split(" · ")[0],
        question=question, citations=list(refs.values())[:3], hook="",
        objective=("分别解释并区分：" + "、".join(concepts[c]["label"] for c in block["concept_ids"])
                   if len(block.get("concept_ids", [])) > 1 else
                   f"结合原文学习「{question['topic']}」。" if question["topic"] else "从原文提炼并解释一个概念。"),
        activity="阅读本节原文，找出支持你判断的定义、条件或步骤。",
        exit_ticket="哪一点还需要查证？",
    )


def passed(attempt):
    return bool(attempt and (attempt.get("reviewed") or (attempt.get("assessment") or {}).get("status") == "passed"))


def checkpoint_question(block, target, learner_topics, evidence):

    topic = target["label"] if target else None
    mastery = learner_topics.get(target["id"], {}).get("mastery") if target else None
    if not evidence:
        level, reason = "unavailable", "缺少可作答的正文"
        prompt = "当前单元的来源只有标题或目录，暂无法生成有原文依据的检查点。"
    elif CODE_EXAMPLE.match(checkpoint_body(evidence).lstrip()) or checkpoint_body(evidence).lstrip().startswith('```'):
        level, reason = "reading", "代码理解 · 解释一处关键操作"
        operation = code_operation(evidence)
        if operation:
            prompt = f"结合下方完整代码，解释 `{operation}` 使用了哪些输入、得到什么结果，以及该结果在后续步骤中的作用。"
        else:
            level, reason = "unavailable", "代码上下文不足"
            prompt = "当前代码不足以支持明确的检查点，请补充完整代码及说明。"
    elif not target:
        level, reason = "reading", "阅读诊断 · 说明判断过程"
        title = re.sub(r"^[\d.]+\s+|^(?:什么是|如何理解)", "", evidence["section"])
        title = re.sub(r"^(?:什么是|如何理解)", "", title)
        if title == "正文":
            title = "本节结论"
        claim = checkpoint_body(evidence).strip().splitlines()[0]
        prompt = f"根据下方原文，解释「{title}」中的这一表述：‘{claim}’。说明其中的对象、操作或关系，以及原文给出的依据；原文未说明的部分请明确指出。"
    elif mastery is None:
        level, reason = "diagnostic", "理解诊断 · 该知识点暂无可评分记录"
        prompt = f"举一个适合使用「{topic}」的具体情境。说明你会怎样识别或使用它，并解释这个判断依据什么。"
    elif mastery < 70:
        level, reason = "review", f"巩固理解 · 当前掌握度 {mastery}/100"
        prompt = f"请举一个容易误用「{topic}」的例子：先说哪里不成立，再说明要改变哪个条件才能成立。"
    else:
        level, reason = "apply", f"迁移应用 · 当前掌握度 {mastery}/100"
        prompt = f"设计两个只改变一个条件的情境，其中一个适合用「{topic}」。预测两种结果，并解释产生差异的原因。"

    version = hashlib.sha256(json.dumps(evidence, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
    return {"id": f"{level}:{target['id'] if target else block['id']}:{version}",
                "concept_id": target["id"] if target else None, "topic": topic,
                "level": level, "reason": reason, "prompt": prompt, "evidence": evidence}


def learning_blocks(documents, attempts, is_heading_fragment, profile, *, reading_block_id=None, plans=None,
                    code_states=None, guidance=None, debug_unlock=False):
    material = course_material(documents)
    if material["knowledge"]["quality"]["status"] in {"needs_review", "needs_material"}:
        return []
    sources = {
        (doc["id"], index): {
            "document_id": doc["id"], "document": doc["name"], "chunk": index,
            "section": part["section"], "snippet": part["snippet"],
        }
        for doc in documents for index, part in enumerate(doc["chunks"], 1)
    }
    # DOCX often stores one paragraph per code line. Recover the entire section
    # before deciding whether a source can support a question, including old uploads.
    for section in reading_sections(documents, sources):
        text = section['text']
        if any(CODE_EXAMPLE.match(line.strip()) or line.strip().startswith('```')
               for line in text.splitlines()):
            for number in range(section['first_chunk'], section['last_chunk'] + 1):
                sources[section['document_id'], number]['snippet'] = text
    chapter_labels = {}
    body_refs = {}

    def usable_body(key):
        if key not in body_refs:
            ref = sources.get(key)
            body_refs[key] = ref is not None and has_learning_content(ref, is_heading_fragment)
        return body_refs[key]

    section_keys, section_parts = {}, {}
    for document, _, title, parts in reading_groups(documents, sources):
        if front_matter(title):
            continue
        section = (document["id"], parts[0][0])
        section_parts[section] = [(document["id"], n) for n, _ in parts if usable_body((document["id"], n))]
        section_keys.update(((document["id"], n), section) for n, _ in parts)

    for key, ref in sources.items():
        title = ref["section"]
        if DOCX_CHAPTER.match(title):
            names = chapter_labels.setdefault(key[0], set())
            names.update((normalized(title), normalized(DOCX_CHAPTER.sub("", title))))
    concepts = {node["id"]: node for node in material["knowledge"]["nodes"]}
    teachings = {}
    for edge in material["plan"]["edges"]:
        if edge["type"] == "teaches":
            teachings.setdefault(edge["from"], []).append(concepts[edge["to"]])

    blocks, reading_seeds, block_order, owners = [], {}, {}, {}
    for lesson in material["plan"]["nodes"]:
        if front_matter(lesson["title"]):
            continue
        source_keys = dict.fromkeys(
            (ref["document_id"], ref["chunk"])
            for concept in teachings.get(lesson["id"], [])
            for ref in concept["sources"]
        )
        refs = [sources[key] for key in source_keys if key in sources][:3]
        sections = list(dict.fromkeys(section_keys[key] for key in source_keys
                                      if key in section_keys and key[0] == lesson["document_id"]
                                      and section_parts[section_keys[key]]))
        new_sections = [section for section in sections if section not in owners]
        for concept in teachings[lesson["id"]]:
            for ref in concept["sources"]:
                owner = owners.get(section_keys.get((ref["document_id"], ref["chunk"])))
                if owner is not None and concept["id"] not in owner:
                    owner.append(concept["id"])
        for position, section in enumerate(new_sections):
            scope = section_parts[section]
            key = lesson["id"] if position == 0 else f"{lesson['id']}:section:{section[1]}"
            reading_seeds[key] = scope
            block_order[key] = section
            extra_concepts = []
            owners[section] = extra_concepts
            blocks.append({
                **{name: lesson[name] for name in (
                    "title", "stage", "minutes", "objective", "hook", "activity", "checkpoint", "exit_ticket",
                )},
                "title": sources[section]["section"] if len(sections) > 1 else lesson["title"],
                "id": key, "citations": refs if len(sections) == 1 else [sources[scope[0]]],
                "content_role": source_role(sources[section]["section"]),
                "question_type": CHECKPOINT_LABELS.get(lesson.get("checkpoint_type"), "教案检查点"),
                "concept_ids": [concept["id"] for concept in teachings[lesson["id"]]
                                if any(section_keys.get((ref["document_id"], ref["chunk"])) == section
                                       for ref in concept["sources"])],
                "origin": "lesson",
                "shared_concepts": extra_concepts,
            })

    for doc in documents:
        sections = set()
        for index in range(1, len(doc["chunks"]) + 1):
            ref = sources[doc["id"], index]
            key = (doc["id"], index)
            section = section_keys.get(key)
            if section is None or section in sections or section in owners or not usable_body(key):
                continue
            sections.add(section)
            reading_seeds[f"source:{doc['id']}:{index}"] = section_parts[section]
            block_order[f"source:{doc['id']}:{index}"] = section
            blocks.append({
                "id": f"source:{doc['id']}:{index}",
                "content_role": source_role(ref["section"]),
                "title": ref["section"], "stage": doc["name"], "minutes": 5,
                "objective": "从本段找出一个可以用原文支持的结论。",
                "hook": "", "activity": "阅读片段，找出一条结论及其依据。",
                "checkpoint": "用自己的话解释一个结论如何成立，并指出原文中支持你判断的句子。",
                "exit_ticket": "如果条件改变，你还需要查证什么？",
                "citations": [ref], "question_type": CHECKPOINT_LABELS["why"], "origin": "source",
            })

    progress = {}
    for attempt in attempts:
        progress.setdefault(attempt["block_id"], []).append(attempt)
    learner_topics = {node["concept_id"]: node for node in profile["nodes"]
                      if node["type"] == "topic" and node.get("concept_id")}
    has_current = False
    blocks = order_learning_blocks(blocks, block_order, material["knowledge"]["edges"], reading_seeds)
    for index, block in enumerate(blocks, 1):
        seed = reading_seeds.get(block["id"])
        extra_concepts = block.pop("shared_concepts", [])
        revision = hashlib.sha256(json.dumps(block, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
        block["id"] += ":" + revision
        if extra_concepts:
            block["concept_ids"] = list(dict.fromkeys([*block.get("concept_ids", []), *extra_concepts]))
            if seed:
                block["title"] = sources[seed[0]]["section"]
            block["objective"] = "分别解释并区分：" + "、".join(concepts[c]["label"] for c in block["concept_ids"])
        history = progress.get(block["id"], [])
        last = next((item for item in reversed(history) if item.get("question", {}).get("kind") != "code"
                     and not item.get("question", {}).get("related_to")), None)
        keys = seed or [(ref["document_id"], ref["chunk"]) for ref in block["citations"]]
        refs = {key: sources[key] for key in keys}
        labels = {label for doc_id, _ in keys for label in chapter_labels.get(doc_id, ())}
        candidate = any(PROGRAMMING.search(ref["section"] + "\n" + ref["snippet"]) for ref in refs.values())
        scope_version = hashlib.sha256(json.dumps(list(refs.values()), ensure_ascii=False).encode()).hexdigest()[:16]
        guide = (guidance or {}).get(block["id"]) or {}
        if guide.get("scope") != scope_version or guide.get('review_version') != CONTENT_REVIEW_VERSION:
            guide = {}
        personalize_checkpoint(block, concepts, learner_topics, refs, labels, history, guide.get("questions", {}),
                               guide.get("reviews", {}), sources)
        plan = (plans or {}).get(block["id"])
        if plan and plan["scope"] != scope_version:
            plan = None
        practice = plan.get("task") if plan else None
        code = (code_states or {}).get(block["id"])
        if code and (not practice or code["task_id"] != practice["id"]):
            code = None
        legacy_done = (not candidate and not practice and any(
            passed(item) and "unit_completed" not in item for item in history
        ))
        done = legacy_done or (all(passed(item["last_attempt"]) for item in block["questions"] if not item.get("related_to"))
                               and (not candidate or plan is not None) and (not practice or passed(code)))
        status = "done" if done else "locked" if has_current else "current"
        has_current |= status == "current"
        if debug_unlock and status == "locked":
            status = "current"
            block["debug_unlocked"] = True
        block.update(index=index, status=status, attempts=len(history), last_attempt=last)
        if status != "locked":
            block["learning_cards"] = guide.get("cards", [])
            block["guidance_reviewed"] = bool(guide)
            block["practice_state"] = "ready" if practice else "pending" if candidate and not plan and not done else "none"
            if practice:
                block["practice"] = {key: value for key, value in practice.items() if key != "cases"}
                block["practice_progress"] = code
            if block["id"] == reading_block_id:
                block["reading"] = reading_sections(documents, keys)
                block["scope_version"] = scope_version
                block["studio_sources"] = list(refs.values())
    return blocks


def order_learning_blocks(blocks, priority, knowledge_edges, reading_seeds=None):
    """Display reading paths in dependency order without changing citation IDs.

    A source section combining interleaved dependencies is split by concept,
    never repaired by deleting a prerequisite.
    """
    for block in blocks:
        block["concept_ids"] = list(dict.fromkeys([*block.get("concept_ids", []), *block.get("shared_concepts", [])]))
    owner = {}
    for block in blocks:
        for concept in block.get("concept_ids", []):
            owner.setdefault(concept, block["id"])
    # A concept may be cited in several sections. It has one assessment owner;
    # another mention must not become an earlier, unconstrained checkpoint.
    for block in blocks:
        block["concept_ids"] = [c for c in block.get("concept_ids", []) if owner[c] == block["id"]]
        if "shared_concepts" in block:
            block["shared_concepts"] = [c for c in block["shared_concepts"] if owner[c] == block["id"]]
    dependencies = [{"from":owner[e["from"]],"to":owner[e["to"]],"type":"prerequisite"}
        for e in knowledge_edges if e["type"]=="prerequisite" and e["from"] in owner and e["to"] in owner
        and owner[e["from"]]!=owner[e["to"]]]
    ids = [b["id"] for b in blocks]
    ranked = {key:i for i,key in enumerate(sorted(ids,key=lambda key:priority[key]))}
    try:
        ordered = prerequisite_order(ids,dependencies,ranked)
    except ValueError:
        # A DAG can acquire a cycle when several concepts share a reading
        # section. Split the assessment focus while retaining the same source
        # context; never remove a concept prerequisite to make the UI sortable.
        split, split_priority = [], {}
        for block in blocks:
            concepts = block.get("concept_ids", [])
            if len(concepts) <= 1:
                split.append(block)
                split_priority[block["id"]] = priority[block["id"]]
                continue
            for concept in concepts:
                part = {**block, "id": f"{block['id']}:focus:{concept}",
                        "concept_ids": [concept], "shared_concepts": [],
                        "split_reason": "同一阅读节包含交错的先修依赖，按概念拆分检查重点。"}
                split.append(part)
                split_priority[part["id"]] = priority[block["id"]]
                if reading_seeds is not None and block["id"] in reading_seeds:
                    reading_seeds[part["id"]] = reading_seeds[block["id"]]
        if len(split) == len(blocks):
            raise ValueError("知识先修关系存在环，无法形成阅读路径。")
        return order_learning_blocks(split, split_priority, knowledge_edges, reading_seeds)
    by_id = {b["id"]:b for b in blocks}
    return [by_id[key] for key in ordered]


def public_blocks(blocks):
    return [
        {key: block[key] for key in ("id", "title", "stage", "index", "status", "minutes", "concept_ids")
         if key in block}
        if block["status"] == "locked" else block
        for block in blocks
    ]


HELP_MODES = {
    "explain": ("提示理解", "指出需要理解的一个概念，给一个思考方向。"),
    "debug": ("排查卡点", "询问实际观察与预期的差异，再提示优先核对的一步。"),
    "quiz": ("练一小题", "提出一道与检查点不同、能用资料回答的迁移题。不要附答案。"),
    "visualize": ("梳理关系", "用少量文字和箭头梳理相关概念或步骤，保留一处让学习者填写。"),
}


def help_fallback(mode):
    return {
        "explain": "先读 [1]，区分其中的条件与结论，再用一句话解释两者如何联系。",
        "debug": "你预期看到什么，实际看到什么？先对照 [1] 核对第一个出现差异的步骤。",
        "quiz": "从 [1] 中选一个条件。如果改变这个条件，原结论还成立吗？说出需要核对的证据。",
        "visualize": "原文给出的条件 [1] → （请填入中间步骤） → 你观察到的结果。",
    }[mode]
