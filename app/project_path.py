"""Project first: plan observable outcomes, ground the concepts, then bind work."""
import re
from typing import Literal
from pydantic import BaseModel, Field, model_validator

from .course_material import (Concept, Knowledge, Lesson, Design, build_knowledge, concept_id,
                              build_teaching_plan, prerequisite_order, course_material)
from .guided_learning import validate_path, make_sections, fingerprint
from .knowledge_quality import QUALITY_VERSION
from .graph_contract import GRAPH_CONTRACT
from .online_learning import ResearchPlan, structured, GraphPatch, apply_graph_patch


class Intake(BaseModel):
    python: Literal["初次接触", "能读写函数", "能独立编程"]
    vision: Literal["刚开始", "处理过图像", "训练过模型"]
    pixels: Literal["每个位置的亮度", "整张图的类别", "还不确定"]
    validation: Literal["用没参与训练的样本", "只看训练成绩", "还不确定"]
    style: Literal["先看例子", "先理解原理", "先动手尝试"]

    def snapshot(self):
        gaps = []
        if self.python == "初次接触":
            gaps.append("先用日常例子解释当前目标所需的最小编程基础")
        if self.pixels != "每个位置的亮度":
            gaps.append("先核对当前任务的具体对象和表示含义，不推定已理解")
        if self.validation != "用没参与训练的样本":
            gaps.append("结合当前目标解释过程反馈与独立结果检查的区别")
        return {**self.model_dump(), "support": gaps,
                "pace": "分步引导" if gaps or self.vision == "刚开始" else "先尝试再讲解"}


class Stage(BaseModel):
    title: str = Field(min_length=3, max_length=60)
    problem: str = Field(min_length=6, max_length=160)
    output: str = Field(min_length=4, max_length=140)
    activity: str = Field(min_length=5, max_length=200)
    check: str = Field(min_length=5, max_length=150)
    path: str = Field(default="", max_length=150)
    criteria: list[str] = Field(min_length=2, max_length=5)


class ProjectPlan(ResearchPlan):
    stages: list[Stage] = Field(min_length=3, max_length=9)

    @model_validator(mode="after")
    def order(self):
        if re.search(r"[A-Za-z_]\w*\.[A-Za-z_]\w*|[A-Za-z_]\w*\([^)]*\)|\[[A-Z]\s*,", self.stages[0].problem):
            raise ValueError("首个问题应从项目输入和用途出发，暂缓框架细节")
        if self.stages[0].path or not any(s.path for s in self.stages):
            raise ValueError("首阶段先观察具体样例，后续必须有可提交的 Python 实践")
        if len({s.title for s in self.stages}) != len(self.stages):
            raise ValueError("阶段重复")
        for s in self.stages:
            if s.path:
                s.path = validate_path(s.path)
            if re.match(r"实现[：:]", s.title) or any(s.title == "实现" + concept for concept in self.essential_concepts):
                raise ValueError("阶段需要可验证的成果")
        return self


def design(goal, intake, workflow=None, core=None):
    return structured(
        GRAPH_CONTRACT + "以code_workflow的blocks为流程主线，按相同顺序一块对应一阶段，阶段总数必须一致，标题照抄块标题。从用户想完成的作品出发，规划顺序相连的阶段，每阶段消费上一步产出，写清实际问题、产出、学生操作和可观察的验收标准。"
        "首阶段围绕一份具体输入和期望输出提出一个日常语言问题，不用框架、代码、维度符号或未讲术语，path留空。"
        "后续需提交代码的阶段给相对.py路径，其余留空。最后在新输入或独立条件下检验目标产出。"
        "已提供code_workflow时阶段标题逐字照抄blocks.title，即使标题不是动宾短语也不得改写。没有code_workflow时阶段标题使用动宾短语。"
        "按实际目标区分任务对象、输入输出和描述粒度，不假定具体样本、属性数值、工具或实现架构。"
        "再从产出反推必要知识，递归到学生能理解的基础，初测仅用于安排支架，不推定已掌握。"
        "每阶段通常首次引入1到3个概念，必要时最多5个，按知识完整性确定数量。查询覆盖基础定义、任务评价与可操作例子。",
        {"goal": goal, "intake": intake, "code_workflow": workflow, "core_graph": core}, ProjectPlan)


class Grounded(Concept):
    stage: int = Field(ge=1, le=9)
    quote: str = Field(min_length=8, max_length=250)
    need: str = Field(min_length=5, max_length=140)


class Mapped(Knowledge):
    concepts: list[Grounded] = Field(min_length=6, max_length=40)


def compact(text):
    return re.sub(r"\s+", "", text).casefold()


def assemble(graph, plan, sources, did):
    texts = {s["id"]: compact(s["text"]) for s in sources}
    groups = [[] for _ in plan.stages]
    index = {}
    for node in graph.concepts:
        if node.stage > len(groups) or node.kind != "concept":
            raise ValueError("阶段编号或概念类型错误：" + node.label)
        if len(compact(node.quote)) < 6 or compact(node.quote) not in texts.get(node.sources[0], ""):
            raise ValueError("缺少可逐字核对的概念依据：" + node.label)
        groups[node.stage-1].append(node.id)
        index[node.id] = node.stage
    if any(not 1 <= len(group) <= 5 for group in groups):
        raise ValueError("每阶段必须首次引入1至5个必要概念，按实际需求归属")
    if len(index) != len(graph.concepts):
        raise ValueError("重复的概念编号")
    identities = set()
    for edge in graph.relations:
        identity = edge.source, edge.target, edge.type
        if identity in identities:
            raise ValueError("关系重复")
        identities.add(identity)
        if edge.source not in index or edge.target not in index or not edge.reason.strip() or not edge.sources:
            raise ValueError("关系缺少端点、原因或来源")
        if edge.type == "prerequisite" and index[edge.source] > index[edge.target]:
            raise ValueError("必要基础必须在使用之前安排：" + edge.source + " → " + edge.target)
    concepts, edges = build_knowledge(graph, did, sources)
    for kind in ("part_of", "is_a"):
        prerequisite_order([v["id"] for v in concepts.values()],
                           [{**e, "type": "prerequisite"} for e in edges if e["type"] == kind])
    for node in graph.concepts:
        concepts[node.id].update(need=node.need, stage=node.stage, quote=node.quote, quote_chunk=node.sources[0])
    order = prerequisite_order([v["id"] for v in concepts.values()], edges)
    lessons = []
    for i, (s, ids) in enumerate(zip(plan.stages, groups), 1):
        ids.sort(key=lambda key: order.index(concepts[key]["id"]))
        lessons.append(Lesson(title=s.title, stage=f"阶段 {i}", minutes=20, concepts=ids,
                              objective=s.output, hook=s.problem, activity=s.activity,
                              checkpoint=s.check, checkpoint_type="application", exit_ticket=s.check))
    result = build_teaching_plan(Design(lessons=lessons, advice=[]), did, concepts, edges)
    result["knowledge"]["quality"] = {"status": "validated", "version": QUALITY_VERSION, "project_first": True}
    return result


class RepairPatch(GraphPatch):
    update_concepts: list[Grounded] = Field(default_factory=list, max_length=40)


class GraphRepairError(ValueError):
    pass


def propose(goal, plan, sources, feedback, intake, previous):
    if previous is not None:
        patch = structured(
            GRAPH_CONTRACT + "只修复反馈明确指出的问题，保留正确部分及原编号。update_concepts为修改或新增后的完整概念。"
            "每阶段1至5个概念，stage从1开始，quote必须逐字摘自sources首个编号的原文。"
            "保留plan.core_graph的核心知识语义，不要求保留原来的节点划分。允许合并同义节点、拆分复合节点，"
            "合并或改名时将原核心名称保留在aliases中，以便核对覆盖。更新所有受影响的边并删除被合并节点。"
            "区分概念定义与实现变体、机制与展示形式，不把不同实现的运行步骤混成统一强先修。"
            "每条反馈先按原文和现有定义核实；互相矛盾的意见以可核验事实与建模规则为准，"
            "禁止撤销已有正确修复来迎合相反意见。使用真实原理或代码证据支持各自定义和用途。"
            "审核每条已有prerequisite，若仅由运行先后、输入产生或一种可替代实现支撑，应改为related并保留解释。"
            "sources字段可以包含多个编号，首个支撑quote，其余支撑定义与原理。若反馈指出缺少联网原理证据，"
            "必须更新该节点sources，选择真实官方教程或论文片段，不能返回空补丁。"
            "remove_relations精确删除错边，add_relations增加或替换有理由和引用的边。"
            "先修从必要基础指向后续，不得违反阶段顺序。缺少依据不得编造。"
            "评分意见中的concept:编号是展示编号，public_to_source_ids将其映射回previous的原编号。"
            "补丁update_concepts.id和边端点必须使用previous原编号，严禁将展示编号当成新增节点。",
            {"goal": goal, "plan": plan.model_dump(), "sources": sources, "intake": intake,
             "previous": previous.model_dump(), "repair": feedback,
             "public_to_source_ids": {concept_id(node.label): node.id for node in previous.concepts}}, RepairPatch, max_tokens=7500)
        graph = apply_graph_patch(previous, patch, Mapped)
        if graph == previous:
            raise GraphRepairError("修复未产生有效修改；反馈可能缺少可执行依据，已保留候选图谱与评分证据")
        return graph
    return structured(
        GRAPH_CONTRACT + "以plan.core_graph为核心，按plan.code_workflow逐块补全定义与必要基础，不能遗漏流程块的知识需求。按已定阶段从真实资料提取知识图谱。stage为首次需要该概念的阶段编号，从1开始，每阶段1至5个，至少6个。"
        "核心图谱是待完善的语义线索，允许合并同义节点和拆分复合节点，aliases保留原核心名称以核验覆盖。"
        "概念kind只用concept，按学习者基础补齐理解下一步所需的最小前置知识，首阶段从可观察对象出发。"
        "need说明为什么本阶段需要此知识。项目标题、操作、API均不可作为知识点。同义合并。"
        "每个概念的quote必须连续逐字摘自sources首个编号的原文，保留原语言，8到250字符，需能支持定义。"
        "原理定义优先引用官方教程或论文，实现行为和用途可引用代码。sources允许多个编号。"
        "每条边给reason和来源编号。prerequisite仅从必要基础指向依赖者，至少2条，不可跨阶段倒序；"
        "contains从整体到组成，is_a从具体到一般，related表达有意义的其他联系。勿强行为连通而编造先修。"
        "数值和属性必须匹配同一对象，不能用另一对象的相似形式作证。没有依据时在反馈中指出缺口。",
        {"goal": goal, "plan": plan.model_dump(), "intake": intake, "sources": sources,
         "repair": feedback}, Mapped, max_tokens=11000)

def audit_graph(goal, plan, did, sources, intake, graph):
    material = assemble(graph, plan, sources, did)
    audit = structured(
        GRAPH_CONTRACT + "你是独立项目审查员。按编号逐一对照每个概念的定义、原文摘录、阶段实际用途，检查支持性与教学跨度。"
        "相似的属性或输出形式不能证明是同一对象，运行输出不能替代原理。检查每个阶段从上一产出如何过渡、"
        "初学者能否在未学习后续概念前完成当前任务，实践要求能否在 Python 中实现。只列出实质性错误。"
        "允许多份真实资料共同支撑一个流程，不要求同一篇原文包含整个项目。两个案例可以是同一范式的不同实现，"
        "不同实现的变体分别核验，不强行合并为必须同时执行的步骤。代码来源同样是实现流程的有效证据，官方原理页补充概念定义。"
        "只审查当前图谱节点及用户明确目标，不把教案中可调整的额外实现细节当作来源缺失。"
        "资料无法支持当前概念定义、对象不一致、缺少必要认知前提放入missing_sources；节点阶段映射、冗余节点和先修顺序错误放入repair。"
        "当前验收产物是知识图谱，未来实践所需的输入、资源和运行结果无需现在交付。"
        "未来实践需有正确原理和可行流程支撑，无需来源已经执行同一项目，不强制具体API位置。"
        "运行配置、数据产生和步骤先后不是认知先修。只有理解后者必须先理解前者才建prerequisite。"
        "两个案例分别支持各自实现，不要求其中一个复现另一个的所有功能。"
        "missing_sources和repair每条必须指出当前concepts中具体节点id及其错误summary或quote，不能仅批评未来活动。",
        {"goal": goal, "profile": intake, "stages": [s.model_dump() for s in plan.stages],
         "concepts": [n.model_dump() for n in graph.concepts], "sources": sources}, GroundingReview, max_tokens=3000)
    if audit.missing_sources:
        raise ValueError("来源不足：" + "；".join(audit.missing_sources))
    if audit.repair:
        raise ValueError("阶段知识需要修正：" + "；".join(audit.repair))
    return material


class GroundingReview(BaseModel):
    missing_sources: list[str]
    repair: list[str]


def outline_material(plan, did):
    # Use only the plan as provenance. Co-occurrence does not imply a prerequisite.
    from .course_material import concept_id
    stages = plan.stages
    groups = [[] for _ in stages]
    chunks, concepts, lessons, edges = [], {}, [], []
    for i, stage in enumerate(stages):
        body = " ".join([stage.problem, stage.output, stage.activity, stage.check, *stage.criteria])
        chunks.append(dict(section="项目计划 · " + stage.title, snippet=body, origin="project_plan"))
    labels = {}
    for label in plan.essential_concepts:
        label = label.strip()[:80]
        if label:
            labels.setdefault(concept_id(label), label)
    for n, (key, label) in enumerate(labels.items()):
        hits = [i for i,c in enumerate(chunks) if label.casefold() in c["snippet"].casefold()]
        i = hits[0] if hits else min(range(len(groups)), key=lambda j:len(groups[j]))
        groups[i].append(key)
        concepts[key] = dict(id=key, type="concept", kind="concept", label=label, aliases=[],
            stage=i+1, summary="项目计划列出的知识，定义待核验。", need=stages[i].problem,
            sources=[dict(document_id=did,chunk=i+1)])
    for i,(stage,ids) in enumerate(zip(stages,groups)):
        if not ids:
            key = concept_id("阶段问题 " + str(i+1))
            while key in concepts:
                key += "_"
            concepts[key] = dict(id=key,type="concept",kind="overview",label=stage.title,aliases=[],
                stage=i+1,summary=stage.problem,need=stage.output,sources=[dict(document_id=did,chunk=i+1)])
            ids.append(key)
        chunks[i]["snippet"] = "项目计划（未核验）：" + chunks[i]["snippet"] + " 候选知识：" + "、".join(concepts[k]["label"] for k in ids)
        for key in ids[1:]:
            edges.append(dict(type="related", **{"from":ids[0],"to":key}, reason="暂列于同一项目阶段，待核验",
                              sources=[dict(document_id=did,chunk=i+1)]))
        lessons.append(Lesson(title=stage.title,stage=f"阶段 {i+1}",minutes=20,concepts=ids,
            objective=stage.output,hook=stage.problem,activity=stage.activity,checkpoint=stage.check,
            checkpoint_type="application",exit_ticket=stage.check))
    result = build_teaching_plan(Design(lessons=lessons, advice=[]),did,concepts,edges)
    result["knowledge"]["quality"] = dict(version=QUALITY_VERSION, project_first=True)
    return result,chunks


def publish(main, c, uid, cid, did, document, intake, priors):
    doc = {**document, "id": did}
    material = course_material([doc])
    sections = make_sections(material, [doc])
    stages = document["project_brief"]["stages"]
    if len(sections) != len(stages):
        raise ValueError("阶段与教案不完整，停止发布")
    goal = document["goal"]
    put = main.put
    sid = put(c, uid, "session", {"title": goal[:100], "guided": True}, cid)
    baseline = put(c, uid, "project_snapshot", {"session_id": sid, "workspace_version": 0, "files": {}}, cid)
    tasks = []
    for i, (section, stage) in enumerate(zip(sections, stages)):
        if section["title"] != stage["title"]:
            raise ValueError("阶段顺序与知识依赖冲突")
        # Work depends on the previous deliverable. Never add that as a concept edge.
        if i and sections[i-1]["id"] not in section["prerequisites"]:
            section["prerequisites"].append(sections[i-1]["id"])
        section.update(problem=stage["problem"], activity=stage["activity"], criteria=stage["criteria"])
        if stage["path"]:
            tasks.append(dict(id=f"task:{len(tasks)+1}", title=stage["title"], path=stage["path"],
                              symbol="", objective=stage["activity"], requirements=stage["criteria"],
                              explanation=stage["check"], section_id=section["id"], concept_ids=section["concept_ids"],
                              baseline_snapshot_id=baseline, prerequisites=[tasks[-1]["id"]] if tasks else []))
    blueprint = {"origin": "project_first", "version": 1, "tasks": tasks, "deliverable": goal}
    run = dict(session_id=sid, goal=goal, document_ids=[did], status="ready", version=1, workspace_version=0,
               sections=sections, material=material, priors=priors, completed={}, intake=intake,
               active_section=sections[0]["id"], action="clarify", pending=None, blueprint=blueprint,
               material_version=fingerprint(material), opening=f"我们要完成的项目：{goal}\n\n{stages[0]['problem']}")
    put(c, uid, "learning_run", run, cid)
    return sid
