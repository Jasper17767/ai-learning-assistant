"""Rebuild reports from preserved real responses, without any new API requests."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.agents import run_workflow
from app.dialogue_branch import classify
from app.prompt_policy import domain_neutral_instruction


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location('generality_eval', ROOT/'scripts/evaluate-generality.py')
    evaluation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluation)
    manifest = load(args.source/'manifest.json')
    results = []
    journal = {'reason': 'Initial report serialization included runtime callable capabilities; real responses were already saved.',
               'api_calls_during_recovery': 0, 'source_manifest_sha256': evaluation.digest(manifest), 'recovered': []}
    for case in manifest['cases']:
        directory = args.source/case['id']/'run-1'
        if (directory/'result.json').exists():
            result = load(directory/'result.json')
            result['original_result_preserved'] = True
        else:
            inputs = load(directory/'input.json')
            material = load(directory/'material.json')
            artifacts = load(directory/'artifacts.json')
            calls = [load(path) for path in sorted(directory.glob('call-*.json'))]
            transport = load(directory/'transport.json')
            used = set()

            def replay(instruction, context, **kwargs):
                for index, call in enumerate(calls):
                    if index not in used and call['instruction'] == domain_neutral_instruction(instruction) and call['context'] == context:
                        used.add(index)
                        if 'response' not in call:
                            raise ValueError('Recorded request had no successful response')
                        yield call['response']
                        return
                raise ValueError('No exact original instruction/context pair exists for replay')

            result = dict(case=case['id'], domain=case['domain'], repeat=1, phase='complete', checks={}, passed=False,
                          report_reconstructed_from_saved_real_responses=True)
            nodes = material['knowledge']['nodes']
            names = {name.casefold() for node in nodes for name in [node['label'], *node.get('aliases', [])]}
            missing = [label for label in case['definitions'] if label.casefold() not in names]
            result['coverage'] = dict(missing=missing, ratio=round(1-len(missing)/len(case['definitions']), 4))
            text, original = json.dumps(material['knowledge'], ensure_ascii=False), json.dumps(case, ensure_ascii=False)
            result['unexpected_subject_terms'] = [term for term in evaluation.SUBJECT_TERMS if term not in original and term in text]
            structure = evaluation.online.structural_review(material, inputs['chunks'], 1)
            result['structural'] = structure
            result['evaluation'] = artifacts['evaluation']
            result['checks'].update(graph_generated=bool(nodes), all_expected_concepts=not missing,
                no_unrelated_subject_terms=not result['unexpected_subject_terms'], structure_and_citations=structure['passed'],
                five_reviews_minimum_95=result['evaluation']['passed'])
            target = next(node for node in nodes if case['target'] in [node['label'], *node.get('aliases', [])])
            refs = [{**inputs['chunks'][ref['chunk']-1], 'document_id': 1, 'document': case['domain'], 'chunk': ref['chunk']} for ref in target['sources']]
            candidates = [{**target, 'refs': refs, 'allow_implicit': True}]
            result['portrait'] = {}
            for kind in ('correct', 'incorrect'):
                assessed = run_workflow('assessment', model=replay, answer=case[kind+'_answer'], candidates=candidates, context=[])
                result['portrait'][kind] = {'data': assessed['data'], 'trace': assessed['trace']}
            good = result['portrait']['correct']['data'].get('observations', [])
            bad = result['portrait']['incorrect']['data'].get('observations', [])
            result['checks']['correct_answer_recognized'] = bool(good) and min(row['score'] for row in good) >= 75
            result['checks']['misconception_recognized'] = bool(bad) and max(row['score'] for row in bad) < 50
            result['routing'] = {}
            for kind, question in [('mainline', '我还没理解'+case['target']+'，能再解释一下吗？'), ('branch', '帮我想一个和本课程无关的猫咪名字。')]:
                result['routing'][kind] = classify(replay, question, case['goal'], {'current_concept':case['target']}, material['knowledge'], [])
                result['checks'][kind+'_route_correct'] = result['routing'][kind]['route'] == kind
            result['actual_models'] = sorted({row['model'] for row in transport})
            result['checks']['real_flash_responses'] = bool(transport) and all(row.get('model','').startswith('deepseek-flash') for row in transport)
            result['instruction_leaks'] = [dict(call=call['number'], term=term) for call in calls for term in evaluation.TERMS if term in call['instruction']]
            result['checks']['no_subject_facts_in_system_instructions'] = not result['instruction_leaks']
            usage = [row['usage'] for row in transport if isinstance(row.get('usage'),dict) and isinstance(row['usage'].get('total_tokens'),int)]
            result['metrics'] = dict(provider='deepseek', model='deepseek-flash', model_calls=len(calls),
                known_total_tokens=sum(row['total_tokens'] for row in usage),
                prompt_tokens=sum(row.get('prompt_tokens',0) for row in usage),
                completion_tokens=sum(row.get('completion_tokens',0) for row in usage), usage_complete=len(usage)==len(calls))
            result['checks']['all_calls_have_usage'] = result['metrics']['usage_complete']
            result['passed'] = all(result['checks'].values())
            result['api_request_seconds'] = round(sum(call['seconds'] for call in calls),2)
            journal['recovered'].append(dict(case=case['id'], exact_original_responses_replayed=len(used)))
        result['evidence_directory'] = str(directory.resolve())
        evaluation.write(args.output/case['id']/'run-1'/'result.json', result)
        results.append(result)
    evaluation.write(args.output/'manifest.json', manifest)
    evaluation.write(args.output/'report-recovery.json', journal)
    evaluation.summarize(results, manifest, args.output)
    print(json.dumps(dict(report=str(args.output/'report.md'), completed=len(results), passed=sum(row['passed'] for row in results),
                         known_total_tokens=sum(row['metrics']['known_total_tokens'] for row in results), api_calls_during_recovery=0), ensure_ascii=False))


if __name__ == '__main__':
    main()
