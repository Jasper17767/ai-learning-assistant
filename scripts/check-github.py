"""Diagnose GitHub access with the application's downloader; never print credentials."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import quote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests

from app.code_research import (
    GitHubAccessError, GitHubNetworkError, GitHubRateLimit, github_json,
    read_code_file, search_github_repositories,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--query', default='pytorch mnist example', help='Repository search query')
    parser.add_argument('--repository', default='pytorch/examples', help='Public repository owner/name')
    parser.add_argument('--path', default='mnist/main.py', help='Source path in that repository')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', args.repository):
        parser.error('--repository must be owner/name')

    report = {
        'token_configured': bool(os.getenv('GITHUB_TOKEN', '').strip()),
        'proxy_schemes': sorted(requests.utils.get_environ_proxies('https://api.github.com/')),
        'checks': [],
    }

    def check(name, operation):
        started = time.monotonic()
        row = {'name': name}
        try:
            value, details = operation()
            row.update(status='ok', **details)
            return value
        except GitHubRateLimit as error:
            row.update(status='rate_limited', resource=error.resource, retry_at=error.retry_at,
                       retry_in_seconds=round(max(0, error.retry_at - time.time())),
                       message='GitHub可连通，但请求被限流；等待恢复或配置服务端GITHUB_TOKEN。')
        except (GitHubNetworkError, GitHubAccessError) as error:
            row.update(status='network_error' if isinstance(error, GitHubNetworkError) else 'access_error',
                       message=str(error))
        except Exception as error:
            # Exception text can include proxy credentials; keep only the type.
            row.update(status='error', error_type=type(error).__name__)
        finally:
            row['seconds'] = round(time.monotonic() - started, 2)
            report['checks'].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    def quota():
        data = github_json('rate_limit')
        resources = {key: data['resources'][key] for key in ('core', 'search')}
        return data, {'resources': resources}

    def search():
        data = search_github_repositories(args.query + ' fork:false archived:false', per_page=3)
        details = {'repositories': [row['full_name'] for row in data.get('items', [])]}
        if data.get('discovery'):
            details['discovery'] = data['discovery']
            details['search_quota_retry_at'] = data.get('search_quota_retry_at')
        return data, details

    base = 'repos/' + quote(args.repository, safe='/')

    def repository():
        data = github_json(base)
        return data, {'repository': args.repository, 'default_branch': data['default_branch']}

    def reference(branch):
        data = github_json(base + '/git/ref/heads/' + quote(branch, safe=''))
        sha = data['object']['sha']
        return sha, {'commit': sha}

    def source(commit):
        url, raw, _ = read_code_file(args.repository, commit, args.path)
        return raw, {'host': urlsplit(url).hostname, 'bytes': len(raw), 'commit': commit, 'path': args.path}

    check('api_quotas', quota)
    check('repository_search', search)
    metadata = check('repository_metadata', repository)
    if metadata:
        commit = check('branch_reference', lambda: reference(metadata['default_branch']))
        if commit:
            check('commit_pinned_source', lambda: source(commit))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(any(row['status'] != 'ok' for row in report['checks']))


if __name__ == '__main__':
    raise SystemExit(main())
