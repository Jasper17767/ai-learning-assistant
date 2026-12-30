"""Project first: plan observable outcomes, ground the concepts, then bind work."""
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from .course_material import (Concept, Knowledge, Lesson, Design, build_knowledge, concept_id,
                              build_teaching_plan, prerequisite_order, course_material)
from .guided_learning import validate_path, make_sections, fingerprint
from .knowledge_quality import QUALITY_VERSION
from .graph_contract import GRAPH_CONTRACT
from .online_learning import ResearchScope, ResearchPlan, structured, GraphPatch, apply_graph_patch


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


class StageContent(BaseModel):
    problem: str = Field(min_length=6, max_length=160)
    output: str = Field(min_length=4, max_length=140)
    activity: str = Field(min_length=5, max_length=200)
    check: str = Field(min_length=5, max_length=150)
    path: str = Field(default="", max_length=150)
    criteria: list[str] = Field(min_length=2, max_length=5)


class Stage(StageContent):
    title: str = Field(min_length=3, max_length=60)


class WorkflowPlanDraft(ResearchScope):
    model_config = ConfigDict(extra='forbid')
    stages: dict[str, StageContent]


class ProjectPlanDraft(ResearchScope):
    model_config = ConfigDict(extra='forbid')
    stages: list[Stage] = Field(min_length=3, max_length=9)

    @model_validator(mode="after")
    def order(self):
        if not any(s.path for s in self.stages):
            raise ValueError("项目计划必须至少包含一个可提交代码的实践阶段，并填写相对.py路径")
        if len({s.title for s in self.stages}) != len(self.stages):
            raise ValueError("阶段重复")
        for s in self.stages:
            if s.path:
                s.path = validate_path(s.path)
            if re.match(r"实现[：:]", s.title) or any(s.title == "实现" + concept for concept in self.essential_concepts):
                raise ValueError("阶段需要可验证的成果")
        return self


class ProjectPlan(ProjectPlanDraft, ResearchPlan):
    pass


class PlanGenerationError(ValueError):
    pass


def design(goal, intake, workflow=None, core=None, feedback=()):
    def finalize(draft):
        if isinstance(draft, WorkflowPlanDraft):
            stages = draft.stages.model_dump() if isinstance(draft.stages, BaseModel) else draft.stages
            if set(stages) != {f'stage_{i}' for i in range(len(workflow['blocks']))}:
                raise ValueError("每个流程块必须对应一个阶段，阶段键必须与Schema一致")
            payload = draft.model_dump(exclude={'stages'})
            payload['stages'] = [dict(title=block['title'], **stages[f'stage_{i}'])
                                 for i, block in enumerate(workflow['blocks'])]
            return ProjectPlan(**payload, code_workflow=workflow, core_graph=core or {})
        if workflow and [s.title for s in draft.stages] != [b['title'] for b in workflow['blocks']]:
            raise ValueError("项目阶段必须与代码流程块一一对应并保持顺序，标题逐字照抄")
        return ProjectPlan(**draft.model_dump(), code_workflow=workflow or {}, core_graph=core or {})

    try:
        return _design(goal, intake, workflow, core, feedback, finalize)
    except (ValueError, OSError) as error:
        raise PlanGenerationError("教学计划生成失败，已保留案例、流程和核心图谱：" + str(error)) from error


def _design(goal, intake, workflow, core, feedback, finalize):
    schema, bindings = ProjectPlanDraft, {}
    if workflow:
        bindings = {f'stage_{i}': {'block_id': block['id'], 'title': block['title']}
                    for i, block in enumerate(workflow['blocks'])}
        stages_schema = create_model('BoundWorkflowStages', __config__=ConfigDict(extra='forbid'),
                                     **{key: (StageContent, ...) for key in bindings})
        schema = create_model('BoundWorkflowPlanDraft', __base__=WorkflowPlanDraft, stages=(stages_schema, ...))
    return structured(
        GRAPH_CONTRACT + "以code_workflow的blocks为流程主线，一块对应一阶段，阶段总数必须一致。从用户想完成的作品出发，规划顺序相连的阶段，每阶段消费上一步产出，写清实际问题、产出、学生操作和可观察的验收标准。"
        "首阶段围绕具体输入和期望输出提问，根据初测安排观察、解释或简单实践；初学者使用日常语言，避免未经说明的术语。"
        "需提交代码的阶段填写相对.py路径，其余留空；至少一个阶段有代码实践，首阶段也可按实际任务提交代码。最后在新输入或独立条件下检验目标产出。"
        "已提供code_workflow时，stages为按Schema固定键的对象，每个键对应stage_bindings中的流程块，只填写该阶段的教学内容；标题和顺序由程序绑定，无需生成title或block_id。没有code_workflow时阶段标题使用动宾短语。"
        "按实际目标区分任务对象、输入输出和描述粒度，不假定具体样本、属性数值、工具或实现架构。"
        "再从产出反推必要知识，递归到学生能理解的基础，初测仅用于安排支架，不推定已掌握。"
        "每阶段通常首次引入1到3个概念，必要时最多5个，按知识完整性确定数量。查询覆盖基础定义、任务评价与可操作例子。"
        "只生成计划字段，各字段简洁，criteria每项一句；code_workflow和core_graph由程序原样绑定，不得在输出中复制案例、代码、流程或图谱。",
        {"goal": goal, "intake": intake, "code_workflow": workflow, "core_graph": core,
         "validation_errors": list(feedback), "stage_bindings": bindings}, schema,
        max_tokens=8500, max_attempts=3, validate_output=finalize)


class Grounded(Concept):
    stage: int = Field(ge=1, le=9)
    quote: str = Field(min_length=8, max_length=250)
    need: str = Field(min_length=5, max_length=140)


class Mapped(Knowledge):
    concepts: list[Grounded] = Field(min_length=6, max_length=40)


class SelectedGrounded(Concept):
    stage: int = Field(ge=1, le=9)
    quote_id: str = Field(min_length=1, max_length=40)
    need: str = Field(min_length=5, max_length=140)


class SelectedMapped(Knowledge):
    concepts: list[SelectedGrounded] = Field(min_length=6, max_length=40)


def compact(text):
    return re.sub(r"\s+", "", text).casefold()


def quote_fragments(sources):
    """Offer bounded, literal spans from each admitted source; never join sources."""
    fragments = []
    for source in sources:
        text, start = source['text'], 0
        while start < len(text):
            end = min(start + 250, len(text))
            if end < len(text):
                boundaries = list(re.finditer(r'[.!?。！？;；]\s|\n', text[start + 100:end]))
                if boundaries:
                    end = start + 100 + boundaries[-1].end()
                elif len(text) - end < 8:
                    end = len(text) - 8
            quote = text[start:end].strip()
            if len(quote) >= 8 and len(compact(quote)) >= 6:
                fragments.append(dict(id=f's{source["id"]}_{start}', source=source['id'], text=quote))
            start = end
    return fragments


class QuoteValidationError(ValueError):
    def __init__(self, issues):
        self.issues = issues
        super().__init__('缺少可逐字核对的概念依据：' + '；'.join(
            f'{item["label"]}（id={item["id"]}，引用={item["sources"]}）' for item in issues))


def quote_issues(graph, sources):
    texts = {s["id"]: compact(s["text"]) for s in sources}
    return [dict(id=node.id, label=node.label, sources=node.sources, quote=node.quote,
                 reason='引文须连续摘自至少一个已引用资料块；不能改写、跨块拼接或引用未列出的资料')
            for node in graph.concepts if len(compact(node.quote)) < 6 or not any(
                compact(node.quote) in texts.get(ref, '') for ref in node.sources)]


def validate_quotes(graph, sources):
    issues = quote_issues(graph, sources)
    if issues:
        raise QuoteValidationError(issues)
    return graph


def bind_quotes(selected, fragments):
    index = {fragment['id']: fragment for fragment in fragments}
    payload = selected.model_dump()
    nodes = payload.get('concepts', payload.get('update_concepts', []))
    for node in nodes:
        quote_id = node.pop('quote_id')
        fragment = index.get(quote_id)
        if fragment is None or fragment['source'] not in node['sources']:
            raise ValueError(f'节点 {node["id"]} 的quote_id={quote_id}不存在或不在该节点sources中')
        node['quote'] = fragment['text']
    return payload


def assemble(graph, plan, sources, did):
    validate_quotes(graph, sources)
    texts = {s["id"]: compact(s["text"]) for s in sources}
    groups = [[] for _ in plan.stages]
    index = {}
    quote_chunks = {}
    for node in graph.concepts:
        if node.stage > len(groups) or node.kind != "concept":
            raise ValueError("阶段编号或概念类型错误：" + node.label)
        quote_chunk = next((ref for ref in node.sources if compact(node.quote) in texts.get(ref, "")), None)
        quote_chunks[node.id] = quote_chunk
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
        concepts[node.id].update(need=node.need, stage=node.stage, quote=node.quote, quote_chunk=quote_chunks[node.id])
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


class SelectedRepairPatch(GraphPatch):
    update_concepts: list[SelectedGrounded] = Field(default_factory=list, max_length=40)


class GraphRepairError(ValueError):
    def __init__(self, message, patch_attempts=None):
        super().__init__(message)
        self.patch_attempts = patch_attempts or []


def propose(goal, plan, sources, feedback, intake, previous):
    fragments = quote_fragments(sources)
    evidence = {'source_catalog': [{key: value for key, value in source.items() if key != 'text'}
                                   for source in sources], 'quote_fragments': fragments}
    if previous is not None:
        attempts = []

        def apply_selected_patch(selected):
            attempt = {'selected_patch': selected.model_dump()}
            attempts.append(attempt)
            try:
                patch = RepairPatch.model_validate(bind_quotes(selected, fragments))
                graph = apply_graph_patch(previous, patch, Mapped)
                validate_quotes(graph, sources)
                if graph == previous:
                    raise ValueError('补丁未改变任何节点或关系；请按repair和quote_issues指定的原编号提交实际修改')
                return graph
            except ValueError as error:
                attempt['validation_error'] = str(error)
                raise

        try:
            return structured(
                GRAPH_CONTRACT + "只修复反馈明确指出的问题，保留正确部分及原编号。update_concepts为修改或新增后的完整概念。"
                "每阶段1至5个概念，stage从1开始。quote_id选择quote_fragments中的片段id，程序原样回填quote；片段source必须列入该节点sources。"
                "选择能直接支持定义的原文片段，不生成或改写引文，不拼接资料块。逐一修复quote_issues中的所有节点。"
                "保留plan.core_graph的核心知识语义，不要求保留原来的节点划分。允许合并同义节点、拆分复合节点，"
                "合并或改名时将原核心名称保留在aliases中，以便核对覆盖。更新所有受影响的边并删除被合并节点。"
                "区分概念定义与实现变体、机制与展示形式，不把不同实现的运行步骤混成统一强先修。"
                "每条反馈先按原文和现有定义核实；互相矛盾的意见以可核验事实与建模规则为准，"
                "禁止撤销已有正确修复来迎合相反意见。使用真实原理或代码证据支持各自定义和用途。"
                "审核每条已有prerequisite，若仅由运行先后、输入产生或一种可替代实现支撑，应改为related并保留解释。"
                "sources字段可以包含多个编号，所选片段引用其中之一，其余支撑定义与原理。若反馈指出缺少联网原理证据，"
                "必须更新该节点sources，选择真实官方教程或论文片段，不能返回空补丁。"
                "remove_relations精确删除错边，add_relations增加或替换有理由和引用的边。"
                "先修从必要基础指向后续，不得违反阶段顺序。缺少依据不得编造。"
                "评分意见中的concept:编号是展示编号，public_to_source_ids将其映射回previous的原编号。"
                "补丁update_concepts.id和边端点必须使用previous原编号，严禁将展示编号当成新增节点。",
                {"goal": goal, "plan": plan.model_dump(), **evidence, "intake": intake,
                 "previous": previous.model_dump(), "repair": feedback,
                 "quote_issues": quote_issues(previous, sources),
                 "public_to_source_ids": {concept_id(node.label): node.id for node in previous.concepts}},
                SelectedRepairPatch, max_tokens=7500, max_attempts=3, validate_output=apply_selected_patch)
        except ValueError as error:
            raise GraphRepairError('修复补丁连续三次未通过校验；已保留候选图谱、逐次补丁与具体错误：' + str(error), attempts) from error
    return structured(
        GRAPH_CONTRACT + "以plan.core_graph为核心，按plan.code_workflow逐块补全定义与必要基础，不能遗漏流程块的知识需求。按已定阶段从真实资料提取知识图谱。stage为首次需要该概念的阶段编号，从1开始，每阶段1至5个，至少6个。"
        "核心图谱是待完善的语义线索，允许合并同义节点和拆分复合节点，aliases保留原核心名称以核验覆盖。"
        "概念kind只用concept，按学习者基础补齐理解下一步所需的最小前置知识，首阶段从可观察对象出发。"
        "need说明为什么本阶段需要此知识。项目标题、操作、API均不可作为知识点。同义合并。"
        "每个概念的quote_id必须选择quote_fragments中的片段id，片段source必须列入该节点sources；程序原样回填quote。"
        "选择能直接支持定义的原文片段，不生成或改写引文，不拼接资料块。"
        "原理定义优先引用官方教程或论文，实现行为和用途可引用代码。sources允许多个编号。"
        "每条边给reason和来源编号。prerequisite仅从必要基础指向依赖者，至少2条，不可跨阶段倒序；"
        "contains从整体到组成，is_a从具体到一般，related表达有意义的其他联系。勿强行为连通而编造先修。"
        "数值和属性必须匹配同一对象，不能用另一对象的相似形式作证。没有依据时在反馈中指出缺口。",
        {"goal": goal, "plan": plan.model_dump(), "intake": intake, **evidence,
         "repair": feedback}, SelectedMapped, max_tokens=11000, max_attempts=3,
        validate_output=lambda selected: validate_quotes(Mapped.model_validate(bind_quotes(selected, fragments)), sources))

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
