"""Verify the real graph UI against an isolated copy of an existing course."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--course-id', type=int)
    parser.add_argument('--artifacts', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='knowledge-graph-smoke-') as temporary:
        directory = Path(temporary)
        artifacts = args.artifacts.resolve() if args.artifacts else directory / 'artifacts'
        artifacts.mkdir(parents=True, exist_ok=True)
        database = directory / 'learning.sqlite3'
        with sqlite3.connect(root / 'data/learning.sqlite3') as source, sqlite3.connect(database) as target:
            source.backup(target)
            rows = target.execute("SELECT uid,course,body FROM items WHERE kind='document' ORDER BY id DESC").fetchall()
            selected = next((row for row in rows if (not args.course_id or row[1] == args.course_id)
                             and json.loads(row[2]).get('material', {}).get('status') == 'ready'), None)
            if not selected:
                raise RuntimeError('An existing course with a ready material graph is required.')
            uid, course_id, _ = selected
            course = json.loads(target.execute("SELECT body FROM items WHERE kind='course' AND id=?", (course_id,)).fetchone()[0])
            # Only the temporary database is renamed: repeated user goals may share a title.
            title = course['name'] + ' [UI check ' + str(course_id) + ']'
            target.execute("UPDATE items SET body=? WHERE kind='course' AND id=?",
                           (json.dumps({**course, 'name': title}, ensure_ascii=False), course_id))
            token = secrets.token_urlsafe(32)
            target.execute('INSERT INTO tokens VALUES (?,?,?)', (hashlib.sha256(token.encode()).hexdigest(), uid, int(time.time()) + 900))
        source.close()
        target.close()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        env = dict(os.environ, LEARNING_DB=str(database))
        for key in ('DEEPSEEK_API_KEY', 'DASHSCOPE_API_KEY', 'OPENAI_API_KEY', 'LEARNING_MYSQL_URL', 'LEARNING_RETRIEVAL'):
            env.pop(key, None)
        process = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', str(port)],
                                   cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        try:
            base = 'http://127.0.0.1:' + str(port)
            for attempt in range(100):
                try:
                    urlopen(base + '/api/health', timeout=1).close()
                    break
                except OSError:
                    if process.poll() is not None:
                        raise RuntimeError('Isolated test service stopped unexpectedly.')
                    time.sleep(.2)
            checks, errors, blocked = {}, [], []
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe', headless=True)
                context = browser.new_context(viewport={'width': 1500, 'height': 1080}, ignore_https_errors=True)
                page = context.new_page()
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.on('pageerror', lambda error: print('BROWSER ERROR:', error, flush=True))

                def readonly(route):
                    if route.request.method != 'GET':
                        blocked.append(route.request.method + ' ' + route.request.url.split('/api/', 1)[-1])
                        route.fulfill(status=403, body='Read-only browser verification')
                    else:
                        route.continue_()

                page.route(base + '/api/**', readonly)
                page.add_init_script('sessionStorage.setItem("learningToken", ' + json.dumps(token) + ');')
                page.goto(base, wait_until='networkidle')
                page.locator('.guided-workspace').wait_for()
                page.wait_for_function("document.querySelector('[data-learning-app]')?.getAttribute('aria-busy')==='false'")
                page.get_by_role('button', name='打开导航', exact=True).click()
                page.get_by_role('button', name=title, exact=True).click()
                page.wait_for_function("document.querySelector('[data-learning-app]')?.getAttribute('aria-busy')==='false'")
                page.get_by_role('button', name='知识图谱', exact=True).click()
                panel = page.get_by_role('region', name='知识图谱探索器')
                panel.locator('.kg-node').first.wait_for()
                node_count = panel.locator('.kg-node').count()
                edge_count = panel.locator('.kg-edge-hit').count()
                checks['existing_course_id'] = course_id
                checks['nodes'] = node_count
                checks['default_prerequisite_edges'] = edge_count
                quality_response = page.request.get(base + f'/api/courses/{course_id}/material',
                    headers={'Authorization': 'Bearer ' + token})
                knowledge = quality_response.json()['data']['knowledge']
                quality = knowledge['quality']
                focus_id = next(edge['from'] for edge in knowledge['edges'] if edge['type'] == 'prerequisite')
                focus_label = next(node['label'] for node in knowledge['nodes'] if node['id'] == focus_id)
                reports = quality.get('documents', [])
                old_reports = [report for report in reports if (report.get('version') or 0) < quality['version']]
                if old_reports and len(old_reports) < len(reports) and quality['status'] == 'mixed_versions':
                    alert = panel.locator('.kg-alert')
                    assert '课程合并图谱' in alert.inner_text()
                    assert '这是旧版图谱' not in alert.inner_text()
                    assert all(report['name'] in alert.inner_text() for report in old_reports)
                    checks['mixed_version_warning_scoped_to_historical_documents'] = True
                    checks['document_versions'] = [{key: report.get(key) for key in ('document_id', 'name', 'version', 'status')}
                        for report in reports]
                    page.screenshot(path=str(artifacts / 'mixed_version_scope_desktop.png'), full_page=True)
                before = panel.locator('.kg-node rect').evaluate_all('(elements)=>elements.map(element=>[element.getAttribute("x"),element.getAttribute("y")])')
                panel.get_by_role('button', name='学生画像', exact=True).click()
                after = panel.locator('.kg-node rect').evaluate_all('(elements)=>elements.map(element=>[element.getAttribute("x"),element.getAttribute("y")])')
                assert before == after
                assert panel.locator('.kg-edge-hit').count() == edge_count
                checks['shared_dependency_layout_without_star_lines'] = True
                for label in ('组成', '特化', '相关'):
                    panel.get_by_role('checkbox', name=re.compile('^' + label)).check()
                checks['all_relation_edges'] = panel.locator('.kg-edge-hit').count()
                assert checks['all_relation_edges'] >= edge_count
                for label in ('组成', '特化', '相关'):
                    panel.get_by_role('checkbox', name=re.compile('^' + label)).uncheck()
                search = panel.get_by_role('searchbox', name='搜索知识点')
                search.fill(focus_label)
                search.press('Enter')
                assert panel.get_by_role('heading', name=focus_label, exact=True).is_visible()
                checks['search_and_keyboard_selection'] = True
                search.fill('')
                panel.get_by_role('button', name='课程图谱', exact=True).click()
                panel.get_by_role('button', name='学生画像', exact=True).click()
                assert panel.get_by_role('heading', name=focus_label, exact=True).is_visible()
                checks['selection_preserved_across_views'] = True
                panel.get_by_role('checkbox', name='仅看选中点的先修／后续路径').check()
                assert panel.locator('.kg-node').count() < node_count
                checks['dependency_path_focus'] = panel.locator('.kg-node').count()
                panel.get_by_role('checkbox', name='仅看选中点的先修／后续路径').uncheck()
                before_zoom = panel.locator('output').inner_text()
                panel.get_by_role('button', name='放大图谱', exact=True).click()
                assert panel.locator('output').inner_text() != before_zoom
                panel.get_by_role('button', name='适应窗口', exact=True).click()
                checks['zoom_and_fit'] = True
                panel.locator('.kg-edge-hit').first.focus()
                page.keyboard.press('Enter')
                page.get_by_role('article', name='关系依据').wait_for()
                panel.get_by_role('button', name='查看关系引用', exact=True).click()
                page.get_by_role('button', name='关闭来源栏', exact=True).wait_for()
                page.get_by_role('button', name='关闭来源栏', exact=True).click()
                panel.get_by_role('button', name='关闭关系详情', exact=True).click()
                checks['edge_reason_and_source_drawer'] = True
                panel.get_by_role('button', name='展开大图', exact=True).click()
                assert 'is-expanded' in panel.get_attribute('class')
                page.keyboard.press('Escape')
                assert 'is-expanded' not in panel.get_attribute('class')
                checks['expanded_view_and_escape'] = True
                panel.get_by_label('认知状态', exact=True).select_option('needs_review')
                assert panel.locator('.kg-search-results').is_visible()
                panel.get_by_label('认知状态', exact=True).select_option('')
                checks['cognitive_filter'] = True
                page.locator('.kg-page').evaluate('element=>element.scrollTop=0')
                page.screenshot(path=str(artifacts / 'learner_graph_desktop.png'), full_page=True)
                page.set_viewport_size({'width': 390, 'height': 844})
                page.wait_for_timeout(300)
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                assert int(panel.locator('output').inner_text().removesuffix('%')) >= 90
                checks['mobile_default_readable_zoom'] = panel.locator('output').inner_text()
                panel.get_by_role('button', name='展开大图', exact=True).click()
                page.screenshot(path=str(artifacts / 'learner_graph_mobile.png'), full_page=True)
                page.keyboard.press('Escape')
                checks['mobile_no_page_horizontal_overflow'] = True
                panel.get_by_role('button', name='进入对应学习任务', exact=True).click()
                page.locator('.guided-workspace').wait_for()
                page.wait_for_function("document.querySelector('[data-learning-app]')?.getAttribute('aria-busy')==='false'")
                page.get_by_role('status').filter(has_text=re.compile('对应|先修|尚无已有')).wait_for()
                checks['existing_task_navigation_without_generation'] = True
                page.set_viewport_size({'width': 1500, 'height': 1080})
                page.get_by_role('button', name='知识图谱', exact=True).click()
                panel.locator('.kg-node').first.wait_for()
                panel.get_by_role('searchbox', name='搜索知识点').fill(focus_label)
                panel.get_by_role('searchbox', name='搜索知识点').press('Enter')
                panel.get_by_role('searchbox', name='搜索知识点').fill('')
                panel.get_by_role('button', name='学生画像', exact=True).click()
                panel.get_by_role('checkbox', name='仅看选中点的先修／后续路径').check()
                panel.get_by_role('button', name='适应窗口', exact=True).click()
                page.locator('.kg-page').evaluate('element=>element.scrollTop=0')
                checks['desktop_dimensions'] = page.evaluate('({width:innerWidth,scrollWidth:document.documentElement.scrollWidth,scrollX:scrollX})')
                assert checks['desktop_dimensions']['scrollWidth'] <= checks['desktop_dimensions']['width']
                page.screenshot(path=str(artifacts / 'dependency_path_desktop.png'), full_page=True)

                def failed_material(route):
                    response = route.fetch()
                    body = response.json()
                    body['data']['knowledge'] = {'nodes': [], 'edges': [], 'quality': {
                        'status': 'needs_review', 'unresolved_issues': [{'type': 'generation_failed'}]}}
                    route.fulfill(response=response, json=body)

                page.route(base + '/api/courses/' + str(course_id) + '/material', failed_material)
                panel.get_by_role('button', name='刷新数据', exact=True).click()
                panel.get_by_role('heading', name='图谱暂不可用，请处理生成失败', exact=True).wait_for()
                assert panel.get_by_role('button', name='打开课程资料处理', exact=True).is_visible()
                assert panel.locator('.kg-node').count() == 0
                checks['injected_empty_failure_visible_without_stale_graph'] = True
                checks['browser_errors'] = errors
                checks['unexpected_write_requests'] = blocked
                assert not errors, errors
                assert not blocked, blocked
                (artifacts / 'browser_checks.json').write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding='utf-8')
                print(json.dumps(checks, ensure_ascii=False, indent=2))
                context.close()
                browser.close()
        finally:
            process.terminate()
            process.wait(timeout=15)


if __name__ == '__main__':
    main()
