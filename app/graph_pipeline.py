"""Code examples -> workflow -> core graph -> research -> five evidenced reviews."""
import copy
import hashlib
import json
from datetime import datetime, timezone
from typing import Literal

from pydantic import Field

from . import online_learning as online
from .code_research import ExampleSearchExhausted, GitHubAccessError, WorkflowSynthesisError, find_examples, synthesize, github_research_session
from .research_budget import ResearchBudgetExceeded
from .course_material import Concept, Knowledge, Relation, build_knowledge
from .web_sources import read_page, search_web
from .course_material import normalized
from .graph_contract import GRAPH_CONTRACT
from .model import ModelServiceError


REVIEWS_PER_CANDIDATE = 5
MAX_CANDIDATES = 6


class CoreConcept(Concept):
    block_id: str


class CoreRelation(Relation):
    type: Literal['prerequisite', 'contains', 'is_a', 'related']


class CoreGraph(Knowledge):
    concepts: list[CoreConcept] = Field(min_length=6, max_length=24)
    relations: list[CoreRelation] = Field(default_factory=list, max_length=160)


class SourceSupplementError(ValueError):
    pass


def build_core(goal, workflow, examples, did, feedback=()):
    chunks = []
    for example in examples:
        for file in example['files']:
            chunks.append({'section': example['repository'] + ':' + file['path'], 'snippet': file['content'],
                           'url': file['url'], 'source_sha256': file['sha256'], 'commit': example['commit'],
                           'role': 'code_example'})
    refs = [{'id': i, 'text': c['snippet'], 'section': c['section']} for i, c in enumerate(chunks, 1)]
    core = online.structured(GRAPH_CONTRACT + '根据综合后的代码流程块提取核心知识图谱，每块至少一个概念，block_id照抄。'
        '只保留理解代码所必需的原子概念，代码能证明用途，原理定义待联网补全；不得把函数、文件或操作步骤作为概念。'
        'sources仅引用真实代码文件编号，不得编造原文。知识先修区别于代码执行顺序。'
        'relations.type只能为prerequisite、contains、is_a、related。边端点照抄concepts.id，禁止自环。'
        'contains方向为整体到部分，is_a为具体到一般，prerequisite为先修到后续。',
        {'goal': goal, 'workflow': workflow.model_dump(), 'code_sources': refs, 'validation_errors': list(feedback)}, CoreGraph, max_tokens=8500)
    blocks = {block.id for block in workflow.blocks}
    if {node.block_id for node in core.concepts} != blocks:
        raise ValueError('核心图谱必须覆盖所有流程块，且不能引用不存在的块')
    ids = {node.id for node in core.concepts}
    for relation in core.relations:
        if relation.source not in ids or relation.target not in ids or relation.source == relation.target:
            raise ValueError('核心图谱边端点不存在或为自环：' + relation.source + ' -> ' + relation.target)
    build_knowledge(core, did, refs)
    return core, chunks


def supplement(goal, plan, workflow, progress, save, bank, accepted, pages, feedback):
    coverage = []
    for block in workflow.blocks:
        progress('searching', '补全流程块：' + block.title, {'block_id': block.id})
        candidates = {}
        errors, queries = [], []
        for query in block.search_queries:
            queries.append(query)
            try:
                for result in search_web(query):
                    candidates.setdefault(result['url'], result)
            except (OSError, ValueError) as error:
                errors.append(str(error)[:200])
        selected_pages = {}
        # Query results precede broad directory fallbacks, which may only cover prerequisites.
        ranked = sorted(candidates, key=lambda url: candidates[url].get('discovery') == 'curated_primary_directory')
        for url in ranked[:12]:
            try:
                page = pages.get(url) or read_page(url)
                pages[page['url']] = page
                if page.get('authority') == 'recognized_primary':
                    selected_pages[page['url']] = page
            except (OSError, ValueError) as error:
                errors.append(str(error)[:200])
            if len(selected_pages) >= 4:
                break
        scoped = plan.model_copy(update={'title': block.title,
                                         'scope': '当前待补全部分：' + block.title + '；' + block.purpose,
                                         'essential_concepts': block.concepts,
                                         'project_deliverables': [block.outputs], 'checkpoints': [block.purpose, block.outputs],
                                         'code_workflow': {'blocks': [block.model_dump()]},
                                         'core_graph': {},
                                         **({'stages': [stage for stage in plan.stages if stage.title == block.title]}
                                            if hasattr(plan, 'stages') else {})})
        block_goal = '为流程块“' + block.title + '”补全原理。用途：' + block.purpose + '。必要概念：' + '、'.join(block.concepts)
        chunks, report = (online.review_sources(block_goal, scoped, selected_pages) if selected_pages else
                          ([], {'accepted': [], 'missing_topics': list(block.concepts)}))
        online.extend_bank(bank, accepted, chunks, report, limit=180_000, project=hasattr(plan, 'stages'))
        urls = [row['url'] for row in report['accepted'] if row['url'] in accepted]
        supplemented = False
        if not urls or report.get('missing_topics'):
            supplemented = True
            initial_review = copy.deepcopy(report)
            progress('searching', '按资料缺口定向补查：' + block.title, {'block_id': block.id})
            existing = {**selected_pages, **pages}
            fetched = online.collect_sources(block_goal, scoped, progress, existing=existing,
                                             feedback=report.get('missing_topics', []) + feedback[:2])
            pages.update(fetched)
            # Review new evidence before cached pages; each call has an eight-page scope.
            ordered = [url for url in fetched if url not in existing] + list(selected_pages) + list(fetched)
            verified = dict(list({url: fetched[url] for url in ordered
                             if url in fetched and fetched[url].get('authority') == 'recognized_primary'}.items())[:8])
            chunks, report = online.review_sources(block_goal, scoped, verified)
            report['initial_review'] = initial_review
            online.extend_bank(bank, accepted, chunks, report, limit=180_000, project=hasattr(plan, 'stages'))
        # A block may reuse an admitted page, but must have a positive, exact-quote review of its own.
        block_records = [*report.get('initial_review', {}).get('accepted', []), *report['accepted']]
        urls = list(dict.fromkeys(row['url'] for row in block_records if row['url'] in accepted))
        coverage.append({'block_id': block.id, 'title': block.title, 'queries': queries, 'urls': urls,
                         'source_review': report, 'supplemented': supplemented, 'errors': errors})
        save('block_research', coverage)
        save('sources', list(pages.values()))
        save('evidence_chunks', bank)
        save('source_review', {'accepted': list(accepted.values()), 'bank_sources': list(accepted.values()),
                              'rejected': [item for block in coverage for item in block['source_review'].get('rejected', [])],
                              'passed': False, 'completed_blocks': len(coverage)})
        if not urls:
            raise SourceSupplementError('定向补查后，流程块仍无可入库的原理证据：' + block.title)
    save('source_review', {'accepted': list(accepted.values()), 'rejected': [item for block in coverage
                          for item in block['source_review'].get('rejected', [])], 'passed': True})
    return coverage


def score_candidate(goal, plan, material, bank, did, progress, save, history):
    # Freeze all five inputs; reviewer calls never see one another's scores.
    candidate = copy.deepcopy(material)
    digest = hashlib.sha256(json.dumps(candidate, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    reviews = []
    for number in range(1, REVIEWS_PER_CANDIDATE + 1):
        progress('evaluating', f'同一候选图谱第 {number}/5 次独立评分', {'candidate_sha256': digest})
        for retry in range(2):
            try:
                review = online.evaluate_graph(goal, plan, copy.deepcopy(candidate), copy.deepcopy(bank), did)
                break
            except (ValueError, OSError) as error:
                history[-1].setdefault('evaluation_errors', []).append({
                    'review_number': number, 'candidate_sha256': digest, 'error': str(error)[:1200]})
                save('attempts', history)
                if retry:
                    raise online.GraphEvaluationError('图谱评分未完成，已保留原图与有效评分：' + str(error)) from error
                progress('evaluating', f'第 {number}/5 次评分请求失败，保留原图重新评分')
        reviews.append({**review, 'review_number': number, 'candidate_sha256': digest})
        history[-1]['reviews'] = reviews
        save('attempts', history)
    lowest = min(reviews, key=lambda row: row['score'])
    minimum = lowest['score']
    passed = all(row['passed'] and row['score'] >= 95 for row in reviews)
    decision = 'accept' if passed else 'restart' if minimum < 85 else 'patch'
    evaluation = {**lowest, 'score': minimum, 'minimum_score': minimum, 'passed': passed,
                  'threshold': 95, 'comparison': '>=', 'review_count': len(reviews),
                  'scores': [row['score'] for row in reviews], 'decision': decision,
                  'candidate_sha256': digest, 'reviews': reviews}
    save('evaluation', evaluation)
    return evaluation


def validate_enrichment(core, workflow, material, bank):
    nodes = material['knowledge']['nodes']
    for concept in core.concepts:
        names = {normalized(name) for name in [concept.label, *concept.aliases]}
        matches = [node for node in nodes if names & {normalized(name) for name in [node['label'], *node.get('aliases', [])]}]
        if not matches:
            raise ValueError('补全图谱遗漏核心知识：' + concept.label)
        if not any(any(1 <= ref['chunk'] <= len(bank) for ref in node.get('sources', [])) for node in matches):
            raise ValueError('核心概念缺少有效来源：' + concept.label)
        expected = next(i for i, block in enumerate(workflow.blocks, 1) if block.id == concept.block_id)
        if any(node.get('stage') and node['stage'] != expected for node in matches):
            raise ValueError('核心知识偏离其代码流程阶段：' + concept.label)


def build_code_material(goal, did, progress, save, intake=None):
    with github_research_session():
        return _build_code_material(goal, did, progress, save, intake)


def _build_code_material(goal, did, progress, save, intake=None):
    from .project_path import design, propose, audit_graph, GraphRepairError, PlanGenerationError
    history, feedback, generations = [], [], {}
    workflow = examples = core = plan = None
    anchor = None
    bank, accepted, pages = [], {}, {}
    restart = True
    generation = 0
    for attempt in range(1, MAX_CANDIDATES + 1):
        graph = None
        row = {'attempt': attempt, 'mode': 'restart' if restart else 'patch',
               'started_at': datetime.now(timezone.utc).isoformat(), 'feedback': feedback}
        history.append(row)
        try:
            if restart:
                if examples is None:
                    row['stage'] = 'examples'
                    generation += 1
                    progress('searching', '从 GitHub 开始构建代码流程范式', {'generation': generation})
                    examples = find_examples(goal, progress, save, feedback)
                    example_policy = {'count': len(examples), 'mode': getattr(examples, 'mode',
                                      'dual' if len(examples) == 2 else 'single')}
                if workflow is None:
                    row['stage'] = 'workflow'
                    progress('generating', '综合代码案例并核验流程证据')
                    workflow = synthesize(goal, examples)
                    save('code_workflow', workflow.model_dump())
                if core is None:
                    row['stage'] = 'core_graph'
                    progress('generating', '按代码流程分块生成核心知识图谱')
                    core, bank = build_core(goal, workflow, examples, did, feedback)
                    save('core_graph', core.model_dump())
                if plan is None:
                    row['stage'] = 'plan'
                    progress('planning', '根据流程块和学习基础生成精简教学计划')
                    plan = (design(goal, intake, workflow.model_dump(), core.model_dump(), feedback) if intake is not None
                            else online.plan_research(goal, workflow.model_dump(), core.model_dump()))
                    plan.code_workflow, plan.core_graph = workflow.model_dump(), core.model_dump()
                if intake is not None and [stage.title for stage in plan.stages] != [block.title for block in workflow.blocks]:
                    plan = None
                    raise ValueError('项目阶段必须与代码流程块一一对应并保持顺序')
                save('plan', plan.model_dump())
                row['stage'] = 'supplement'
                coverage = supplement(goal, plan, workflow, progress, save, bank, accepted, pages, feedback)
                generations[str(generation)] = {'code_examples': examples, 'example_policy': example_policy, 'code_workflow': workflow.model_dump(),
                    'core_graph': core.model_dump(), 'chunks': copy.deepcopy(bank), 'sources': list(pages.values())}
                save('generation_sources', generations)
                restart = False
            row['generation'] = generation
            row['stage'] = 'graph'
            refs = [{'id': i, 'text': c['snippet'], 'section': c['section'], 'url': c['url']}
                    for i, c in enumerate(bank, 1)]
            for ref, chunk in zip(refs, bank):
                ref['role'] = chunk.get('role', 'principle')
            progress('generating', '根据逐块原理证据补全图谱' if anchor is None else '依据五次评分证据局部修改图谱')
            if intake is not None:
                graph = propose(goal, plan, refs, feedback, intake, anchor)
                row['candidate'] = graph.model_dump()
                material = audit_graph(goal, plan, did, refs, intake, graph)
            else:
                material = online.generate_online_graph(goal, plan, did, refs, feedback, anchor)
                graph = material
            validate_enrichment(core, workflow, material, bank)
            row['stage'] = 'evaluation'
            evaluation = score_candidate(goal, plan, material, bank, did, progress, save, history)
            row.update(evaluation=evaluation, material=copy.deepcopy(material), sources_count=len(refs))
            feedback = list(dict.fromkeys(note for review in evaluation['reviews'] for note in online.repair_notes(review)))
            # Keep machine-checkable review evidence alongside all repair instructions.
            feedback.append('评分原文证据：' + json.dumps([{'review_number': review['review_number'],
                'critical_issues': review['semantic'].get('critical_issues', []),
                'incorrect_relations': review['semantic'].get('incorrect_relations', []),
                'missing_concepts': review['semantic'].get('missing_concepts', []),
                'deductions': [dimension for dimension in review['semantic'].get('dimensions', [])
                              if dimension['points'] < online.RUBRIC[dimension['name']]]}
                for review in evaluation['reviews']], ensure_ascii=False))
            decision = evaluation['decision']
            row['decision'] = decision
            if decision == 'accept':
                material['knowledge']['code_workflow'] = workflow.model_dump()
                return {'name': plan.title + '（代码驱动课程）', 'origin': 'web_research', 'goal': goal,
                        'chunks': bank, 'web_sources': list(accepted.values()), 'project_brief': plan.model_dump(),
                        'code_examples': examples, 'example_policy': example_policy, 'code_workflow': workflow.model_dump(), 'core_graph': core.model_dump(),
                        'block_research': coverage, 'evaluation': evaluation,
                        'material': {'status': 'ready', **material, 'agent_trace': [
                            {'agent': 'code_first_graph', 'status': 'model', 'rounds': attempt}]}}
            if decision == 'restart':
                progress('planning', '五次评分最低分低于85，重新搜索案例并重建全部流程')
                restart, anchor = True, None
                workflow = examples = core = plan = None
                bank, accepted, pages = [], {}, {}
            else:
                progress('generating', '五次评分未全部达标，保留正确部分并按证据局部修复')
                anchor = graph
        except ModelServiceError as error:
            error.stage = row.get('stage', 'model')
            row.update(error=str(error), decision=error.code)
            feedback = [str(error)]
            save('failure', error.as_failure())
            save('sources', list(pages.values()))
            save('evidence_chunks', bank)
            raise
        except PlanGenerationError as error:
            row.update(error=str(error), decision='plan_failed')
            save('failure', {'code': 'plan_failed', 'stage': 'plan', 'reason': str(error)})
            raise
        except GraphRepairError as error:
            row.update(error=str(error), decision='repair_stalled')
            row['patch_attempts'] = error.patch_attempts
            save('failure', {'code': 'repair_stalled', 'stage': 'graph', 'reason': str(error)})
            raise
        except online.GraphEvaluationError as error:
            row.update(error=str(error), decision='evaluation_failed')
            save('failure', {'code': 'evaluation_failed', 'stage': 'evaluation', 'reason': str(error)})
            raise
        except SourceSupplementError as error:
            row.update(error=str(error), decision='source_supplement_failed')
            save('failure', {'code': 'source_supplement_failed', 'stage': 'supplement', 'reason': str(error)})
            raise
        except WorkflowSynthesisError as error:
            row.update(error=str(error), decision='workflow_failed')
            save('failure', {'code': 'workflow_failed', 'stage': 'workflow', 'reason': str(error)})
            raise
        except ExampleSearchExhausted as error:
            row.update(error=str(error), decision='search_exhausted')
            raise
        except ResearchBudgetExceeded as error:
            row.update(error=str(error), decision=error.code)
            raise
        except GitHubAccessError as error:
            row.update(error=str(error), decision='blocked_external_access')
            raise
        except (ValueError, OSError) as error:
            row['error'] = str(error)[:1500]
            if hasattr(error, 'issues'):
                row['validation_issues'] = error.issues
            feedback = [row['error']] + feedback[:8]
            # A failed review never counts as a low score or authorizes publication.
            row['decision'] = 'retry_incomplete'
            # Keep a generated candidate for evidence-directed repair after validation failures.
            if not restart and graph is not None:
                anchor = graph
        finally:
            save('attempts', history)
            save('repair_status', {'round': attempt, 'generation': generation, 'mode': row['mode'],
                                  'sources': len(accepted),
                                  'decision': row.get('decision'), 'issues': feedback[:5],
                                  'scores': [r['evaluation']['score'] for r in history if r.get('evaluation')]})
    last = history[-1]
    if last.get('error'):
        stage = {'workflow': '综合代码流程', 'core_graph': '核心图谱', 'plan': '教学计划',
                 'supplement': '原理资料补全', 'graph': '图谱生成与校验', 'evaluation': '图谱评分'}.get(last.get('stage'), '构建')
        save('failure', {'code': 'stage_retry_exhausted', 'stage': last.get('stage'), 'reason': last['error']})
        raise ValueError(f'{stage}连续重试后仍失败：{last["error"]}；未发布图谱，已保留案例与执行记录。')
    raise ValueError(f'已达到{MAX_CANDIDATES}次候选构建上限，尚未满足同一图谱五次评分最低分≥95及证据检查；'
                     '未发布图谱，已保留代码案例、分块补全和评分证据，可重新提交继续构建。')
