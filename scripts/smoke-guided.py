"""Browser smoke test against an isolated backup of an existing local course.

No provider calls and no changes to the original database. Requires Playwright
and Microsoft Edge. Pass --artifacts to retain screenshots of the tested UI.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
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
    parser.add_argument('--artifacts', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='guided-smoke-') as temp:
        database = Path(temp) / 'learning.sqlite3'
        with sqlite3.connect(root / 'data/learning.sqlite3') as source, sqlite3.connect(database) as target:
            source.backup(target)
            course = target.execute("SELECT uid,course,body FROM items WHERE kind='document' ORDER BY id").fetchall()
            selected = next((row for row in course if json.loads(row[2]).get('material', {}).get('status') == 'ready'), None)
            if not selected:
                raise RuntimeError('Browser smoke test needs an existing course with a ready material graph.')
            uid, cid, _ = selected
            course_title = json.loads(target.execute("SELECT body FROM items WHERE id=? AND kind='course'", (cid,)).fetchone()[0])['name']
            token = secrets.token_urlsafe(32)
            target.execute('INSERT INTO tokens VALUES (?,?,?)', (hashlib.sha256(token.encode()).hexdigest(), uid, int(time.time()) + 600))
        source.close()
        target.close()
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        env = dict(os.environ, LEARNING_DB=str(database))
        for key in ('DEEPSEEK_API_KEY', 'LEARNING_MYSQL_URL', 'LEARNING_RETRIEVAL'):
            env.pop(key, None)
        process = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', str(port)],
                                   cwd=root, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            base = f'http://127.0.0.1:{port}'
            for _ in range(60):
                try:
                    urlopen(base + '/api/health', timeout=1).close()
                    break
                except OSError:
                    time.sleep(.2)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe', headless=True)
                page = browser.new_page(viewport={'width': 1500, 'height': 1000}, device_scale_factor=1, ignore_https_errors=True)
                errors = []
                page.on('pageerror', lambda error: errors.append(str(error)))
                page.on('pageerror', lambda error: print('BROWSER ERROR:', error))
                page.on('console', lambda message: print('BROWSER CONSOLE:', message.text) if message.type == 'error' else None)
                page.add_init_script('sessionStorage.setItem("learningToken", ' + json.dumps(token) + ');')
                page.goto(base, wait_until='networkidle')
                page.locator('.guided-workspace').wait_for()
                # Switch to a ready course through the app's own course selector.
                if not page.get_by_text(course_title, exact=True).first.is_visible():
                    page.get_by_role('button', name='打开导航', exact=True).click()
                    page.get_by_role('button', name=course_title, exact=True).click()
                page.get_by_role('button', name='新建学习对话', exact=True).click()
                page.get_by_label('对话名称', exact=True).fill('CNN 项目学习')
                page.get_by_label('项目学习目标', exact=True).fill('学习卷积神经网络，建立用于手写数字识别的模型，理解数据准备、训练与评价流程。')
                page.get_by_role('button', name='创建并开始学习', exact=True).click()
                page.get_by_label('你的理解、问题或代码修改说明', exact=True).wait_for(timeout=20000)
                assert not page.locator('#guided-simulation-body').is_visible()
                page.get_by_role('button', name='查看掌握度详情', exact=True).click()
                page.locator('.guided-score-modal[open]').wait_for()
                assert '待验证' in page.locator('.guided-score-modal').inner_text()
                page.keyboard.press('Escape')
                assert not page.locator('.guided-score-modal').is_visible()
                page.get_by_role('button', name='收起学习目录', exact=True).click()
                assert 'index-collapsed' in page.locator('.guided-workspace').get_attribute('class')
                page.get_by_role('button', name='展开学习目录', exact=True).click()
                page.get_by_role('button', name='专注对话', exact=True).click()
                assert not page.locator('.guided-code-panel').is_visible()
                page.get_by_role('button', name='专注代码', exact=True).click()
                assert not page.locator('.guided-dialogue').is_visible()
                page.get_by_role('button', name='并排视图', exact=True).click()
                separator = page.get_by_role('separator', name='调整对话与代码宽度')
                separator.focus()
                page.keyboard.press('ArrowLeft')
                assert separator.get_attribute('aria-valuenow') == '50'
                bounds = separator.bounding_box()
                page.mouse.move(bounds['x'] + 2, bounds['y'] + 50)
                page.mouse.down()
                page.mouse.move(bounds['x'] + 32, bounds['y'] + 50)
                page.mouse.up()
                assert float(separator.get_attribute('aria-valuenow')) > 50
                assert page.locator('.study-card').count() == 0
                assert page.locator('#studio-assistant').count() == 0
                initial_action = page.locator('.guided-workspace-actions').first.get_by_role('button').first
                if initial_action.count() and initial_action.inner_text().startswith('新建 '):
                    path = initial_action.inner_text().removeprefix('新建 ').strip()
                    initial_action.click()
                    page.get_by_label('编辑 Python 文件 ' + path, exact=True).wait_for()
                    assert page.get_by_label('编辑 Python 文件 ' + path, exact=True).input_value() == ''
                # Create and edit complete files, switching without losing drafts.
                for name in ('model.py', 'train.py'):
                    if page.locator('.guided-files').get_by_role('button', name=name, exact=True).count():
                        continue
                    page.get_by_role('button', name='新建 Python 文件', exact=True).click()
                    page.get_by_label('Python 相对路径', exact=True).fill(name)
                    page.get_by_role('button', name='创建', exact=True).click()
                    page.get_by_label('编辑 Python 文件 ' + name, exact=True).wait_for()
                page.locator('.guided-files').get_by_role('button', name='model.py', exact=True).click()
                code = 'import torch\nfrom torch import nn\n\nclass DigitCNN(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.conv = nn.Conv2d(1, 8, kernel_size=3)\n\n    def forward(self, images):\n        return self.conv(images)\n'
                page.get_by_label('编辑 Python 文件 model.py', exact=True).fill(code)
                assert page.locator('.guided-highlight .py-keyword').count() > 0
                assert page.locator('.guided-line-numbers').inner_text().startswith('1\n2\n3')
                page.get_by_label('编辑 Python 文件 model.py', exact=True).evaluate('(e)=>e.setSelectionRange(15,15)')
                page.locator('.guided-files').get_by_role('button', name='train.py', exact=True).click()
                # Intentionally incomplete syntax tests deterministic diagnostics.
                page.get_by_label('编辑 Python 文件 train.py', exact=True).fill('from model import DigitCNN\n\nmodel = DigitCNN(\n')
                page.locator('.guided-files').get_by_role('button', name='model.py *', exact=True).click()
                assert page.get_by_label('编辑 Python 文件 model.py', exact=True).input_value() == code
                assert page.get_by_label('编辑 Python 文件 model.py', exact=True).evaluate('(e)=>e.selectionStart') == 15
                page.get_by_role('button', name='保存全部', exact=True).click()
                page.wait_for_function("document.querySelector('.guided-code-panel .guided-muted')?.textContent === '已保存'")
                page.reload(wait_until='networkidle')
                page.locator('.guided-files').get_by_role('button', name='model.py', exact=True).click()
                page.get_by_label('编辑 Python 文件 model.py', exact=True).wait_for()
                assert page.get_by_label('编辑 Python 文件 model.py', exact=True).input_value() == code
                page.get_by_role('button', name='展开模拟结果', exact=True).click()
                page.get_by_label('入口文件', exact=True).select_option('train.py')
                page.get_by_role('button', name='模拟运行', exact=True).click()
                page.locator('.guided-simulation-result').wait_for()
                assert '预计错误' in page.locator('.guided-simulation-result').inner_text()
                page.get_by_role('button', name='将结果带入对话', exact=True).click()
                assert page.locator('.guided-attached').count() == 1
                # Review the actual project (not a simulation), returning deterministic
                # syntax diagnostics to the same conversation without a provider call.
                page.get_by_role('button', name='项目要求', exact=True).click()
                page.locator('.guided-project-modal[open]').wait_for()
                assert page.locator('.guided-project-task').count() >= 5
                assert 'model.py' in page.locator('.guided-project-modal').inner_text()
                page.locator('.guided-project-modal').get_by_role('button', name='检查整个项目', exact=True).click()
                page.locator('.guided-review-report').wait_for()
                assert '语法' in page.locator('.guided-log').inner_text()
                page.locator('.guided-review-report summary').click()
                assert 'train.py' in page.locator('.guided-review-report').inner_text()
                page.get_by_role('button', name='更多文件操作', exact=True).click()
                page.get_by_role('button', name='讨论选中代码', exact=True).wait_for()
                page.get_by_label('编辑 Python 文件 model.py', exact=True).evaluate('(e)=>e.setSelectionRange(0,12)')
                page.get_by_role('button', name='讨论选中代码', exact=True).click()
                assert 'model.py' in page.locator('.guided-attached').last.inner_text()
                if args.artifacts:
                    args.artifacts.mkdir(parents=True, exist_ok=True)
                    page.screenshot(path=str(args.artifacts / 'workspace_redesign_desktop.png'), full_page=True)
                # Send through the real offline API; text is stored and remains retryable.
                page.get_by_label('你的理解、问题或代码修改说明', exact=True).fill('我认为输入是图像，输出是类别。<img src=x onerror=alert(1)>')
                page.get_by_role('button', name='发送', exact=True).click()
                page.get_by_role('button', name='重试本轮评估', exact=True).wait_for()
                assert page.locator('.guided-log img').count() == 0
                page.get_by_role('button', name='重试本轮评估', exact=True).click()
                page.wait_for_function("!document.querySelector('.guided-log').getAttribute('aria-busy') || document.querySelector('.guided-log').getAttribute('aria-busy')==='false'")
                assert page.locator('.guided-message.is-student').count() == 2
                page.get_by_role('button', name='专注代码', exact=True).click()
                page.set_viewport_size({'width': 900, 'height': 900})
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                page.locator('.guided-mobile').get_by_role('button', name='学习对话', exact=True).click()
                assert page.locator('.guided-dialogue').is_visible()
                assert not page.locator('.guided-code-panel').is_visible()
                page.locator('.guided-mobile').get_by_role('button', name='代码与模拟', exact=True).click()
                assert page.locator('.guided-editor').is_visible()
                # Mobile panes remain usable, and local unsaved edits recover.
                page.set_viewport_size({'width': 390, 'height': 844})
                page.locator('.guided-mobile').get_by_role('button', name='代码与模拟', exact=True).click()
                page.locator('.guided-files').get_by_role('button', name='train.py', exact=True).click()
                draft = 'from model import DigitCNN\n\nmodel = DigitCNN()\n'
                page.get_by_label('编辑 Python 文件 train.py', exact=True).fill(draft)
                page.once('dialog', lambda dialog: dialog.accept())
                page.reload(wait_until='networkidle')
                page.locator('.guided-mobile').get_by_role('button', name='代码与模拟', exact=True).click()
                page.locator('.guided-files').get_by_role('button', name='train.py *', exact=True).click()
                assert page.get_by_label('编辑 Python 文件 train.py', exact=True).input_value() == draft
                page.get_by_role('button', name='展开模拟结果', exact=True).click()
                assert page.locator('.guided-stale').is_visible()
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                if args.artifacts:
                    page.screenshot(path=str(args.artifacts / 'workspace_redesign_mobile.png'), full_page=True)
                # Native modal keyboard focus stays inside the dialog on a phone.
                page.locator('.guided-mobile').get_by_role('button', name='目录', exact=True).click()
                page.get_by_role('button', name='新建学习对话', exact=True).click()
                page.get_by_label('对话名称', exact=True).wait_for()
                for _ in range(9):
                    page.keyboard.press('Tab')
                    assert page.evaluate("document.querySelector('.guided-create').contains(document.activeElement)")
                page.keyboard.press('Escape')
                assert page.locator('.guided-create').count() == 0
                assert not errors, errors
                page.locator('.guided-project-switch').click()
                assert page.get_by_role('button', name='新建学习对话', exact=True).count() == 1
                assert page.locator('.guided-project-menu').get_by_role('button', name='新建学习对话', exact=True).count() == 0
                page.locator('.guided-project-switch').click()
                page.locator('.guided-index-footer').get_by_role('button', name='资料与图谱', exact=True).click()
                page.get_by_role('dialog', name='学习目标与课程资料', exact=True).wait_for()
                assert page.locator('.guided-create').count() == 0
                page.get_by_role('dialog', name='学习目标与课程资料', exact=True).get_by_role('button', name='关闭', exact=True).click()
                auth_headers = {'Authorization': 'Bearer ' + token}
                session_response = page.request.get(base + f'/api/courses/{cid}/sessions', headers=auth_headers)
                test_sid = next(item['id'] for item in reversed(session_response.json()['data']) if item.get('guided'))
                state_url = base + f'/api/sessions/{test_sid}/learning-state'
                before_delete = page.request.get(state_url, headers=auth_headers).json()['data']
                active_section = before_delete['active_section']
                section_title = next(section['title'] for section in before_delete['sections'] if section['id'] == active_section)
                assert any(turn['section_id'] == active_section for turn in before_delete['turns'])
                delete_button = page.get_by_role('button', name='删除“' + section_title + '”的对话记录', exact=True)
                assert delete_button.is_enabled()
                delete_button.click()
                page.locator('.guided-delete-modal[open]').wait_for()
                assert '学习路径、完成进度' in page.locator('.guided-delete-modal').inner_text()
                page.locator('.guided-delete-modal').get_by_role('button', name='取消', exact=True).click()
                assert page.request.get(state_url, headers=auth_headers).json()['data']['turns'] == before_delete['turns']
                delete_button.click()
                if args.artifacts:
                    assert page.get_by_role('button', name='确认删除对话记录', exact=True).evaluate('(button)=>getComputedStyle(button).color') == 'rgb(255, 255, 255)'
                    page.screenshot(path=str(args.artifacts / 'section_delete_confirmation_mobile.png'), full_page=True)
                with page.expect_response(lambda response: response.request.method == 'DELETE' and '/sections/' in response.url) as deletion:
                    page.get_by_role('button', name='确认删除对话记录', exact=True).click()
                assert deletion.value.status == 200
                page.locator('.guided-delete-modal[open]').wait_for(state='hidden')
                after_delete = page.request.get(state_url, headers=auth_headers).json()['data']
                assert not any(turn['section_id'] == active_section for turn in after_delete['turns'])
                assert after_delete['turns'] == [turn for turn in before_delete['turns'] if turn['section_id'] != active_section]
                for key in ('sections', 'completed', 'evidence', 'files', 'active_section', 'workspace_version'):
                    assert after_delete[key] == before_delete[key], key
                assert delete_button.is_disabled()
                page.once('dialog', lambda dialog: dialog.accept())
                page.reload(wait_until='networkidle')
                page.locator('.guided-mobile').get_by_role('button', name='目录', exact=True).click()
                assert page.get_by_role('button', name='删除“' + section_title + '”的对话记录', exact=True).is_disabled()
                assert page.request.get(state_url, headers=auth_headers).json()['data']['turns'] == after_delete['turns']
                assert page.locator('.guided-section-row').count() == len(before_delete['sections'])
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                if args.artifacts:
                    page.screenshot(path=str(args.artifacts / 'section_history_deleted_mobile.png'), full_page=True)
                    page.set_viewport_size({'width': 1500, 'height': 1000})
                    page.screenshot(path=str(args.artifacts / 'section_history_deleted_desktop.png'), full_page=True)
                    (args.artifacts / 'dialogue_deletion_checks.json').write_text(json.dumps({
                        'passed': True, 'cancel_preserves_history': True, 'delete_persists_after_reload': True,
                        'section_progress_evidence_files_preserved': True, 'delete_does_not_activate_section': True,
                        'duplicate_new_dialogue_removed': True, 'sources_and_new_dialogue_have_distinct_roles': True,
                        'no_horizontal_overflow': True, 'browser_errors': errors,
                    }, ensure_ascii=False, indent=2), encoding='utf-8')
                assert not errors, errors
                browser.close()
                print('Browser checks passed: project workflow, desktop/mobile draft recovery, section history deletion and cancellation, preserved learning state, deletion persistence, and distinct source/dialogue entries.')
        finally:
            process.terminate()
            process.wait(timeout=10)


if __name__ == '__main__':
    main()
