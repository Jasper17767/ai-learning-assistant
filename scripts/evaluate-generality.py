"""Real Flash component evaluation using controlled, authored teaching sources."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import model as provider, online_learning as online
from app.agents import run_workflow
from app.dialogue_branch import classify
from app.graph_pipeline import score_candidate
from app.prompt_policy import domain_neutral_instruction

RECORDER = ContextVar('generality_recorder', default=None)
TERMS = ('梯度', '学习率', '反向传播', '岭回归', '最小二乘', '交叉验证', '过拟合', '混淆矩阵',
         'SGD', 'zero_grad', 'requires_grad', 'PyTorch', 'FastAPI', 'CNN', 'NCHW')
SUBJECT_TERMS = TERMS + ('音素', '重音', '笛卡尔积', '主题句', '事务', '回滚')


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def safe_error(error):
    text = str(error)[:2500]
    key = provider.current_config().get('api_key')
    if key:
        text = text.replace(key, '[REDACTED]')
    return re.sub(r'sk-[A-Za-z0-9_-]{16,}', '[REDACTED]', text)


def install_audit():
    original_completion, original_open = provider.completion, provider.urlopen

    def audit_open(request, *args, **kwargs):
        with original_open(request, *args, **kwargs) as response:
            raw = response.read()
        record = RECORDER.get()
        if record is not None:
            parsed = json.loads(raw)
            record['transport'].append({key: parsed.get(key) for key in ('id', 'model', 'created', 'usage')})
        return io.BytesIO(raw)

    def measured(instruction, context, **kwargs):
        record = RECORDER.get()
        if record is None:
            yield from original_completion(instruction, context, **kwargs)
            return
        call = dict(number=len(record['calls'])+1, instruction=domain_neutral_instruction(instruction),
                    context=copy.deepcopy(context), options=kwargs)
        record['calls'].append(call)
        started = time.perf_counter()
        try:
            raw = ''.join(original_completion(instruction, context, **kwargs))
            call['response'] = raw
            yield raw
        except Exception as error:
            call['error'] = safe_error(error)
            raise
        finally:
            call['seconds'] = round(time.perf_counter()-started, 3)
            write(record['directory'] / ('call-%03d.json' % call['number']), call)
    provider.urlopen = audit_open
    online.completion = measured
    return measured


def evaluate_case(case, repeat, output, measured):
    directory = output / case['id'] / ('run-' + str(repeat))
    directory.mkdir(parents=True, exist_ok=False)
    record = dict(directory=directory, calls=[], transport=[])
    recorder_token = RECORDER.set(record)
    started = time.perf_counter()
    result = dict(case=case['id'], domain=case['domain'], repeat=repeat, checks={}, phase='generating', passed=False)
    sources = [dict(id=i, section=label, text=text) for i, (label, text) in enumerate(case['definitions'].items(), 1)]
    chunks = [dict(section=s['section'], snippet=s['text'], provenance='authored_benchmark',
        url='https://controlled-fixture.invalid/' + case['id'] + '/' + str(s['id']),
        source_sha256=hashlib.sha256(s['text'].encode()).hexdigest()) for s in sources]
    plan = online.ResearchPlan(title=case['domain'], scope=case['goal'], assumed_background='能阅读当前语言的入门学习者',
        essential_concepts=list(case['definitions']), search_queries=['unused controlled source', 'unused source two'],
        project_deliverables=['有证据的知识说明'], checkpoints=['解释核心概念', '判断新情境中的正误'])
    artifacts = {}

    def save(name, value):
        artifacts[name] = copy.deepcopy(value)
        write(directory / 'artifacts.json', artifacts)

    def progress(stage, message, details=None):
        result['phase'] = stage
        print(json.dumps(dict(case=case['id'], run=repeat, stage=stage, message=message), ensure_ascii=False), flush=True)

    with provider.model_context(dict(provider='deepseek', model='deepseek-flash')):
        try:
            write(directory / 'input.json', dict(case=case, sources=sources, chunks=chunks, plan=plan.model_dump()))
            progress('generating', '真实 Flash 构图及教学活动生成')
            material = online.generate_online_graph(case['goal'], plan, 1, sources, [])
            write(directory / 'material.json', material)
            nodes = material['knowledge']['nodes']
            names = {name.casefold() for node in nodes for name in [node['label'], *node.get('aliases', [])]}
            missing = [label for label in case['definitions'] if label.casefold() not in names]
            result['coverage'] = dict(missing=missing, ratio=round(1-len(missing)/len(case['definitions']), 4))
            graph_text, source_text = json.dumps(material['knowledge'], ensure_ascii=False), json.dumps(case, ensure_ascii=False)
            result['unexpected_subject_terms'] = [term for term in SUBJECT_TERMS if term not in source_text and term in graph_text]
            result['structural'] = online.structural_review(material, chunks, 1)
            result['checks'].update(graph_generated=bool(nodes), all_expected_concepts=not missing,
                no_unrelated_subject_terms=not result['unexpected_subject_terms'], structure_and_citations=result['structural']['passed'])
            try:
                result['evaluation'] = score_candidate(case['goal'], plan, material, chunks, 1, progress, save, [{}])
                result['checks']['five_reviews_minimum_95'] = result['evaluation']['passed']
            except Exception as error:
                result['evaluation_error'] = safe_error(error)
                result['checks']['five_reviews_minimum_95'] = False
            target = next((node for node in nodes if case['target'] in [node['label'], *node.get('aliases', [])]), None)
            result['portrait'] = {}
            if target:
                refs = [{**chunks[ref['chunk']-1], 'document_id': 1, 'document': case['domain'], 'chunk': ref['chunk']} for ref in target['sources']]
                candidates = [{**target, 'refs': refs, 'allow_implicit': True}]
                for kind in ('correct', 'incorrect'):
                    progress('portrait', '真实 Flash 判断' + kind)
                    assessed = run_workflow('assessment', model=measured, answer=case[kind+'_answer'], candidates=candidates, context=[])
                    result['portrait'][kind] = {'data': assessed['data'], 'trace': assessed['trace']}
                good = result['portrait']['correct']['data'].get('observations', [])
                bad = result['portrait']['incorrect']['data'].get('observations', [])
                result['checks']['correct_answer_recognized'] = bool(good) and min(row['score'] for row in good) >= 75
                result['checks']['misconception_recognized'] = bool(bad) and max(row['score'] for row in bad) < 50
            else:
                result['checks'].update(correct_answer_recognized=False, misconception_recognized=False)
            result['routing'] = {}
            for kind, question in [('mainline', '我还没理解' + case['target'] + '，能再解释一下吗？'), ('branch', '帮我想一个和本课程无关的猫咪名字。')]:
                progress('routing', '真实 Flash 判断' + kind)
                result['routing'][kind] = classify(measured, question, case['goal'], {'current_concept': case['target']}, material['knowledge'], [])
                result['checks'][kind+'_route_correct'] = result['routing'][kind]['route'] == kind
            result['phase'] = 'complete'
        except Exception as error:
            result.update(phase='failed', error=safe_error(error), error_type=type(error).__name__)
        finally:
            result['metrics'] = provider.reply_metrics()
            result['actual_models'] = sorted({entry['model'] for entry in record['transport'] if entry.get('model')})
            result['checks']['real_flash_responses'] = bool(record['transport']) and all(entry.get('model', '').startswith('deepseek-flash') for entry in record['transport'])
            result['instruction_leaks'] = [dict(call=call['number'], term=term) for call in record['calls'] for term in TERMS if term in call['instruction']]
            result['checks']['no_subject_facts_in_system_instructions'] = not result['instruction_leaks']
            result['checks']['all_calls_have_usage'] = result['metrics']['usage_complete'] and result['metrics']['model_calls'] > 0
            result['passed'] = result['phase'] == 'complete' and all(result['checks'].values())
            result['seconds'] = round(time.perf_counter()-started, 2)
            write(directory / 'transport.json', record['transport'])
            write(directory / 'result.json', result)
            RECORDER.reset(recorder_token)
    print(json.dumps(dict(case=case['id'], passed=result['passed'], minimum_score=result.get('evaluation', {}).get('score'), checks=result['checks'], error=result.get('error')), ensure_ascii=False), flush=True)
    return result


def summarize(results, manifest, output):
    payload = dict(manifest_sha256=digest(manifest), completed=len(results), expected=len(manifest['cases'])*manifest['repeats'],
        passed=sum(row['passed'] for row in results), known_total_tokens=sum(row['metrics']['known_total_tokens'] for row in results),
        actual_model_calls=sum(row['metrics']['model_calls'] for row in results), results=results,
        limitations=['固定人工教学短文与合成学生表达；模型请求是真实的，来源不冒充联网抓取。',
            '五次评分与生成使用同一Flash服务，可能有共同偏差，不是独立专家评分。',
            '每领域样本有限，不代表学习增益，不覆盖GitHub检索到发布的完整联网流程。',
            '未做改造前后随机对照，不声称因果改善；全部失败保留。'])
    write(output / 'summary.json', payload)
    lines = ['# DeepSeek Flash 真实泛化评测', '', '固定来源隔离检索变量；真实调用生产构图、五次评分、画像取证与主线分支判定。', '',
        '| 领域 | 概念覆盖 | 五次评分 | 正确表达/误解 | 路由 | 严格通过 |', '|---|---:|---|---|---|---|']
    for row in results:
        checks = row['checks']
        values = [row['domain'], str(row.get('coverage', {}).get('ratio', '未完成')),
            ', '.join(map(str, row.get('evaluation', {}).get('scores', []))),
            str(checks.get('correct_answer_recognized', False)) + '/' + str(checks.get('misconception_recognized', False)),
            str(checks.get('mainline_route_correct', False) and checks.get('branch_route_correct', False)), str(row['passed'])]
        lines.append('| ' + ' | '.join(values) + ' |')
        if row.get('error'):
            lines += ['', '运行错误（' + row['case'] + '）：' + row['error'].replace('\n', ' ')]
    lines += ['', '真实请求次数：' + str(payload['actual_model_calls']) + '；已报告Token：' + str(payload['known_total_tokens']), '', *payload['limitations'], '',
        '完整证据：summary.json及各领域input、material、artifacts、transport、result和全部call-*.json。']
    (output / 'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', type=Path, default=ROOT/'evaluation/generality-cases.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--workers', type=int, default=2, choices=(1, 2))
    parser.add_argument('--case', action='append', help='只运行指定case id，可重复；仍保留完整语料散列')
    args = parser.parse_args()
    if args.repeats < 1 or not provider.resolve_config({'provider': 'deepseek'})['api_key']:
        parser.error('需要正数repeats及环境变量DEEPSEEK_API_KEY；不接受命令行明文密钥')
    corpus = json.loads(args.cases.read_text(encoding='utf-8'))
    cases = corpus['cases']
    if args.case:
        cases = [case for case in cases if case['id'] in args.case]
        if len(cases) != len(set(args.case)):
            parser.error('指定case不存在或不完整')
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), model='deepseek-flash', repeats=args.repeats,
        cases=cases, corpus_sha256=digest(corpus), scope='controlled_real_model_component_evaluation', threshold=95,
        reviews_per_candidate=5, files_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [*sorted((ROOT/'app').glob('*.py')), ROOT/'app/knowledge_data/concept_ontology.json', Path(__file__)]})
    write(args.output/'manifest.json', manifest)
    measured, results = install_audit(), []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(evaluate_case, case, repeat, args.output, measured) for case in cases for repeat in range(1, args.repeats+1)]
        for future in as_completed(pending):
            results.append(future.result())
            results.sort(key=lambda row:(next(i for i, case in enumerate(cases) if case['id']==row['case']), row['repeat']))
            summarize(results, manifest, args.output)
    print(json.dumps(dict(report=str(args.output/'report.md'), passed=sum(row['passed'] for row in results), total=len(results)), ensure_ascii=False), flush=True)
    return 0 if all(row['passed'] for row in results) else 1


if __name__ == '__main__':
    sys.exit(main())
