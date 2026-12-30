"""Run live case discovery for a saved goal without publishing or changing its job."""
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

from app.code_research import find_examples, github_research_session, synthesize
from app import code_research
from app.graph_pipeline import build_core
from app.model import model_context, reply_metrics
from app.project_path import design


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=int, required=True)
    parser.add_argument('--database', type=Path, default=ROOT / 'data/learning.sqlite3')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--handoff', action='store_true', help='Also verify workflow, core graph and teaching plan using real models')
    parser.add_argument('--replay-candidates', action='store_true', help='Replay the saved repository names; fetch files and perform all model reviews anew')
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + '?mode=ro', uri=True) as connection:
        row = connection.execute("SELECT body FROM items WHERE id=? AND kind='research_run'", (args.job,)).fetchone()
    if row is None:
        parser.error('research job not found')
    job = json.loads(row[0])
    report = dict(source_job=args.job, goal=job['goal'], database_modified=False, events=[], artifacts={})
    report['discovery_mode'] = 'recorded_candidates' if args.replay_candidates else 'live_search'
    discovery_context = nullcontext()
    if args.replay_candidates:
        names = job.get('github_search', {}).get('repositories', [])
        if not names:
            parser.error('No saved repository candidates to replay')
        discovery_context = patch.object(code_research, 'search_github_repositories', return_value={
            'discovery': 'recorded_candidates', 'items': [{'full_name': name} for name in names]})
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
    with model_context({'provider': 'deepseek', 'model': 'deepseek-flash'}), github_research_session(), discovery_context:
        try:
            examples = find_examples(job['goal'], progress, save)
            report['example_count'] = len(examples)
            report['mode'] = getattr(examples, 'mode', 'dual')
            report['search_passed'] = True
            if args.handoff:
                workflow = synthesize(job['goal'], examples)
                save('code_workflow', workflow.model_dump())
                progress('generating', '流程证据校验通过，继续核验核心图谱与计划')
                core, bank = build_core(job['goal'], workflow, examples, args.job)
                save('core_graph', core.model_dump())
                plan = design(job['goal'], job['intake'], workflow.model_dump(), core.model_dump())
                save('plan', plan.model_dump())
                report['handoff_passed'] = True
            report['passed'] = True
        except Exception as error:
            report.update(passed=False, error_type=type(error).__name__, error=str(error))
            print(type(error).__name__, str(error)[:1500], flush=True)
        report['metrics'] = reply_metrics()
    persist()
    print(json.dumps({key: report.get(key) for key in ['passed', 'search_passed', 'handoff_passed', 'example_count', 'mode']}, ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
