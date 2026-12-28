"""Code examples -> workflow -> core graph -> research -> five evidenced reviews."""
import copy
import hashlib
import json
from datetime import datetime, timezone

from pydantic import Field

from . import online_learning as online
from .code_research import GitHubAccessError, find_examples, synthesize
from .course_material import Concept, Knowledge, build_knowledge
from .web_sources import read_page, search_web
from .course_material import normalized


REVIEWS_PER_CANDIDATE = 5
MAX_CANDIDATES = 6


class CoreConcept(Concept):
    block_id: str


class CoreGraph(Knowledge):
    concepts: list[CoreConcept] = Field(min_length=6, max_length=24)


def build_core(goal, workflow, examples, did):
    chunks = []
    for example in examples:
        for file in example['files']:
            chunks.append({'section': example['repository'] + ':' + file['path'], 'snippet': file['content'],
                           'url': file['url'], 'source_sha256': file['sha256'], 'commit': example['commit'],
                           'role': 'code_example'})
    refs = [{'id': i, 'text': c['snippet'], 'section': c['section']} for i, c in enumerate(chunks, 1)]
    core = online.structured('根据综合后的代码流程块提取核心知识图谱，每块至少一个概念，block_id照抄。'
        '只保留理解代码所必需的原子概念，代码能证明用途，原理定义待联网补全；不得把函数、文件或操作步骤作为概念。'
        'sources仅引用真实代码文件编号，不得编造原文。知识先修区别于代码执行顺序。',
        {'goal': goal, 'workflow': workflow.model_dump(), 'code_sources': refs}, CoreGraph, max_tokens=8500)
    blocks = {block.id for block in workflow.blocks}
    if {node.block_id for node in core.concepts} != blocks:
        raise ValueError('核心图谱必须覆盖所有流程块，且不能引用不存在的块')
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
        for url in list(candidates)[:8]:
            try:
                page = pages.get(url) or read_page(url)
                pages[page['url']] = page
                if page.get('authority') == 'recognized_primary':
                    selected_pages[page['url']] = page
            except (OSError, ValueError) as error:
                errors.append(str(error)[:200])
            if len(selected_pages) >= 4:
                break
        if not selected_pages:
            raise ValueError('流程块没有取得可核验的权威原文：' + block.title)
        scoped = plan.model_copy(update={'scope': plan.scope + '\n当前待补全部分：' + block.title + '；' + block.purpose,
                                         'essential_concepts': block.concepts})
        chunks, report = online.review_sources(goal, scoped, selected_pages)
        online.extend_bank(bank, accepted, chunks, report, limit=180_000)
        # A block may reuse an admitted page, but must have a positive, exact-quote review of its own.
        urls = [row['url'] for row in report['accepted'] if row['url'] in accepted]
        coverage.append({'block_id': block.id, 'title': block.title, 'queries': queries, 'urls': urls,
                         'source_review': report, 'errors': errors})
        save('block_research', coverage)
        save('sources', list(pages.values()))
        save('evidence_chunks', bank)
        if not urls:
            raise ValueError('流程块的原理补全资料未通过证据审查：' + block.title)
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
        review = online.evaluate_graph(goal, plan, copy.deepcopy(candidate), copy.deepcopy(bank), did)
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
        if not any(any(1 <= ref['chunk'] <= len(bank) and bank[ref['chunk']-1].get('role') != 'code_example'
                       for ref in node.get('sources', [])) for node in matches):
            raise ValueError('核心概念尚未获得联网原理证据：' + concept.label)
        expected = next(i for i, block in enumerate(workflow.blocks, 1) if block.id == concept.block_id)
        if any(node.get('stage') and node['stage'] != expected for node in matches):
            raise ValueError('核心知识偏离其代码流程阶段：' + concept.label)


def build_code_material(goal, did, progress, save, intake=None):
    from .project_path import design, propose, audit_graph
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
                generation += 1
                progress('searching', '从 GitHub 开始构建代码流程范式', {'generation': generation})
                examples = find_examples(goal, progress, save, feedback)
                example_policy = {'count': len(examples), 'mode': 'dual' if len(examples) == 2 else 'single_rate_limited'}
                workflow = synthesize(goal, examples)
                save('code_workflow', workflow.model_dump())
                progress('generating', '按代码流程分块生成核心知识图谱')
                core, bank = build_core(goal, workflow, examples, did)
                save('core_graph', core.model_dump())
                plan = (design(goal, intake, workflow.model_dump(), core.model_dump()) if intake is not None
                        else online.plan_research(goal, workflow.model_dump(), core.model_dump()))
                plan.code_workflow, plan.core_graph = workflow.model_dump(), core.model_dump()
                if intake is not None and [stage.title for stage in plan.stages] != [block.title for block in workflow.blocks]:
                    raise ValueError('项目阶段必须与代码流程块一一对应并保持顺序')
                save('plan', plan.model_dump())
                accepted, pages, anchor = {}, {}, None
                coverage = supplement(goal, plan, workflow, progress, save, bank, accepted, pages, feedback)
                generations[str(generation)] = {'code_examples': examples, 'example_policy': example_policy, 'code_workflow': workflow.model_dump(),
                    'core_graph': core.model_dump(), 'chunks': copy.deepcopy(bank), 'sources': list(pages.values())}
                save('generation_sources', generations)
                restart = False
            row['generation'] = generation
            refs = [{'id': i, 'text': c['snippet'], 'section': c['section'], 'url': c['url']}
                    for i, c in enumerate(bank, 1)]
            progress('generating', '根据逐块原理证据补全图谱' if anchor is None else '依据五次评分证据局部修改图谱')
            if intake is not None:
                graph = propose(goal, plan, refs, feedback, intake, anchor)
                row['candidate'] = graph.model_dump()
                material = audit_graph(goal, plan, did, refs, intake, graph)
            else:
                material = online.generate_online_graph(goal, plan, did, refs, feedback, anchor)
                graph = material
            validate_enrichment(core, workflow, material, bank)
            evaluation = score_candidate(goal, plan, material, bank, did, progress, save, history)
            row.update(evaluation=evaluation, material=copy.deepcopy(material), sources_count=len(refs))
            feedback = list(dict.fromkeys(note for review in evaluation['reviews'] for note in online.repair_notes(review)))
            # Keep machine-checkable review evidence alongside all repair instructions.
            feedback.append('评分原文证据：' + json.dumps([review['semantic'] for review in evaluation['reviews']], ensure_ascii=False))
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
            else:
                progress('generating', '五次评分未全部达标，保留正确部分并按证据局部修复')
                anchor = graph
        except GitHubAccessError as error:
            row.update(error=str(error), decision='blocked_external_access')
            raise
        except (ValueError, OSError) as error:
            row['error'] = str(error)[:1500]
            feedback = [row['error']] + feedback[:8]
            # A failed review never counts as a low score or authorizes publication.
            row['decision'] = 'retry_incomplete'
            # Keep a generated candidate for evidence-directed repair after validation failures.
            if not restart and graph is not None:
                anchor = graph
        finally:
            save('attempts', history)
            save('repair_status', {'round': attempt, 'generation': generation, 'mode': row['mode'],
                                  'decision': row.get('decision'), 'issues': feedback[:5],
                                  'scores': [r['evaluation']['score'] for r in history if r.get('evaluation')]})
    raise ValueError(f'已达到{MAX_CANDIDATES}次候选构建上限，尚未满足同一图谱五次评分最低分≥95及证据检查；'
                     '未发布图谱，已保留代码案例、分块补全和评分证据，可重新提交继续构建。')
