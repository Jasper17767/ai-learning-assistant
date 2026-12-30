"""Replay a saved research job without changing its course or execution record."""
import argparse
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import sqlite3
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import graph_pipeline as pipeline
from app import online_learning as online
from app import project_path
from app.code_research import CodeWorkflow
from app.model import model_context, reply_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=int, required=True)
    parser.add_argument('--database', type=Path, default=ROOT / 'data/learning.sqlite3')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runs', type=int, choices=range(1, 6), default=3)
    parser.add_argument('--continue-build', action='store_true', help='Use real source research and all five graph reviews after planning')
    parser.add_argument('--reuse-supplement', type=Path, help='Reuse all completed block research from an earlier replay of the same job')
    parser.add_argument('--reuse-plan', action='store_true', help='Use the saved plan to reproduce the same stages')
    parser.add_argument('--reuse-pages', action='store_true', help='Reuse downloaded page bodies; rerun all source reviews')
    parser.add_argument('--reuse-job-supplement', action='store_true', help='Reuse completed, approved source research stored in this job')
    parser.add_argument('--repair-saved-candidate', action='store_true', help='Start by repairing the last stored candidate; rerun audits and five scores')
    parser.add_argument('--reuse-candidate', type=Path, help='Use a candidate from a same-job replay with identical evidence; rerun audits and all five scores')
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + '?mode=ro', uri=True) as connection:
        row = connection.execute("SELECT body FROM items WHERE id=? AND kind='research_run'", (args.job,)).fetchone()
    if row is None:
        parser.error('research job not found')
    job = json.loads(row[0])
    report = {'source_job': args.job, 'goal': job['goal'], 'reused_stages': ['examples', 'workflow', 'core_graph'],
              'planning_runs': [], 'events': [], 'artifacts': {}, 'database_modified': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def persist():
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    def save(name, value):
        report['artifacts'][name] = copy.deepcopy(value)
        persist()

    def progress(stage, message, details=None):
        report['events'].append(dict(at=time.time(), stage=stage, message=message, details=details or {}))
        persist()
        print(stage, message, flush=True)

    try:
        if args.reuse_plan:
            plan = project_path.ProjectPlan.model_validate(job['plan'])
            report['reused_stages'].append('plan')
        for number in range(1, 1 if args.reuse_plan else args.runs + 1):
            requests = []
            completion = online.completion
            def observed_completion(instruction, context, **options):
                requests.append({'format_errors': context.get('format_errors', []), 'max_tokens': options.get('max_tokens')})
                yield from completion(instruction, context, **options)
            with model_context({'provider': 'deepseek', 'model': 'deepseek-flash'}):
                started = time.monotonic()
                with patch.object(online, 'completion', observed_completion):
                    plan = project_path.design(job['goal'], job['intake'], job['code_workflow'], job['core_graph'])
                report['planning_runs'].append(dict(run=number, seconds=round(time.monotonic() - started, 2),
                    plan=plan.model_dump(), metrics=reply_metrics(), requests=requests))
            persist()
            print('plan', number, 'passed', report['planning_runs'][-1]['metrics'], flush=True)
        if args.continue_build:
            examples = job['code_examples']['accepted']
            workflow = CodeWorkflow.model_validate(job['code_workflow'])
            core = pipeline.CoreGraph.model_validate(job['core_graph'])
            chunks = [dict(section=example['repository'] + ':' + file['path'], snippet=file['content'],
                           url=file['url'], source_sha256=file['sha256'], commit=example['commit'], role='code_example')
                      for example in examples for file in example['files']]
            supplement_context = nullcontext()
            if args.reuse_pages:
                original_supplement = pipeline.supplement
                report['reused_stages'].append('downloaded_pages_only')
                def seeded_supplement(goal, plan, workflow, progress, save, bank, accepted, pages, feedback):
                    pages.update({page['url']: copy.deepcopy(page) for page in job.get('sources', [])})
                    return original_supplement(goal, plan, workflow, progress, save, bank, accepted, pages, feedback)
                supplement_context = patch.object(pipeline, 'supplement', seeded_supplement)
            if args.reuse_supplement or args.reuse_job_supplement:
                previous = (json.loads(args.reuse_supplement.read_text(encoding='utf-8')) if args.reuse_supplement
                            else {'source_job': args.job, 'artifacts': job})
                cached = previous['artifacts']
                if previous['source_job'] != args.job or not cached.get('source_review', {}).get('passed'):
                    raise ValueError('Only completed block research from the same job can be reused')
                if {b['block_id'] for b in cached['block_research'] if b['urls']} != {b.id for b in workflow.blocks}:
                    raise ValueError('Cached research does not cover every workflow block')
                report['reused_stages'].append('supplement')
                def restore_supplement(goal, plan, workflow, progress, save, bank, accepted, pages, feedback):
                    bank[:] = copy.deepcopy(cached['evidence_chunks'])
                    accepted.update({r['url']: copy.deepcopy(r) for r in cached['source_review']['accepted']})
                    pages.update({p['url']: copy.deepcopy(p) for p in cached['sources']})
                    for name in ['evidence_chunks', 'source_review', 'block_research', 'sources']:
                        save(name, cached[name])
                    return copy.deepcopy(cached['block_research'])
                supplement_context = patch.object(pipeline, 'supplement', restore_supplement)
            repair_context = nullcontext()
            if args.repair_saved_candidate and args.reuse_candidate:
                raise ValueError('Choose repair-saved-candidate or reuse-candidate')
            if args.repair_saved_candidate:
                candidates = [attempt['candidate'] for attempt in job.get('attempts', []) if attempt.get('candidate')]
                if not candidates or not args.reuse_plan or not (args.reuse_supplement or args.reuse_job_supplement):
                    raise ValueError('Repair replay requires a saved candidate and its original plan and admitted sources')
                saved_candidate = project_path.Mapped.model_validate(candidates[-1])
                original_propose = project_path.propose
                report['reused_stages'].append('candidate_for_repair')
                def repair_saved(goal, plan, sources, feedback, intake, previous):
                    if previous is None:
                        previous = saved_candidate.model_copy(deep=True)
                        feedback = ['按quote_issues逐一修复所有无效引文'] + list(feedback)
                    return original_propose(goal, plan, sources, feedback, intake, previous)
                repair_context = patch.object(project_path, 'propose', repair_saved)
            if args.reuse_candidate:
                replay = json.loads(args.reuse_candidate.read_text(encoding='utf-8'))
                if not args.reuse_plan or not args.reuse_job_supplement or replay['source_job'] != args.job:
                    raise ValueError('Candidate replay requires the original job, plan and approved source research')
                if replay['artifacts']['evidence_chunks'] != job['evidence_chunks']:
                    raise ValueError('Candidate replay sources differ from the original job')
                candidates = [a['candidate'] for a in replay['artifacts']['attempts'] if a.get('candidate')]
                candidate = project_path.Mapped.model_validate(candidates[-1])
                original_propose = project_path.propose
                report['reused_stages'].append('repaired_candidate')
                used_candidate = False
                def reuse_candidate(goal, plan, sources, feedback, intake, previous):
                    nonlocal used_candidate
                    if not used_candidate:
                        used_candidate = True
                        return candidate.model_copy(deep=True)
                    return original_propose(goal, plan, sources, feedback, intake, previous)
                repair_context = patch.object(project_path, 'propose', reuse_candidate)
            # Only completed historical stages are reused. Downstream research, validation and scoring are real.
            with (patch.object(pipeline, 'find_examples', return_value=examples),
                  patch.object(pipeline, 'synthesize', return_value=workflow),
                  patch.object(pipeline, 'build_core', side_effect=lambda *a: (core.model_copy(deep=True), copy.deepcopy(chunks))),
                  patch.object(project_path, 'design', side_effect=lambda *a: plan.model_copy(deep=True)),
                  supplement_context,
                  repair_context,
                  model_context({'provider': 'deepseek', 'model': 'deepseek-flash'})):
                document = pipeline.build_code_material(job['goal'], args.job, progress, save, job['intake'])
                report['document'] = document
                report['build_metrics'] = reply_metrics()
                report['build_passed'] = document['evaluation']['passed']
        report['passed'] = True
    except Exception as error:
        report.update(passed=False, error_type=type(error).__name__, error=str(error))
        print(type(error).__name__, str(error)[:1500], flush=True)
    persist()
    print(json.dumps({'passed': report['passed'], 'output': str(args.output)}, ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
