import argparse
import json
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--course-id", type=int, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    account = json.loads((root / "data/online-acceptance-account.json").read_text(encoding="utf-8"))
    response = requests.post(args.base + "/api/auth/login", json=account, timeout=30)
    response.raise_for_status()
    token = response.json()["data"]["token"]
    headers = {"Authorization": "Bearer " + token}
    courses = requests.get(args.base + "/api/courses", headers=headers, timeout=30).json()["data"]
    course = next(item for item in courses if item["id"] == args.course_id)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    errors, blocked, checks = [], [], {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path="C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 1050}, ignore_https_errors=True,
                                      record_video_dir=str(args.artifacts / "video"))
        page = context.new_page()
        page.on("pageerror", lambda error: errors.append(str(error)))
        def readonly(route):
            if route.request.method != "GET":
                blocked.append(route.request.method + " " + route.request.url.split("/api/", 1)[-1])
                route.fulfill(status=403, body="Read-only browser verification")
            else:
                route.continue_()
        page.route(args.base + "/api/**", readonly)
        page.add_init_script("sessionStorage.setItem('learningToken', " + json.dumps(token) + ");")
        page.goto(args.base, wait_until="networkidle")
        page.locator(".guided-workspace").wait_for()
        page.wait_for_function("document.querySelector('[data-learning-app]')?.getAttribute('aria-busy')==='false'")
        page.get_by_role("button", name="打开导航", exact=True).click()
        page.get_by_role("button", name=course["name"], exact=True).last.click()
        page.wait_for_function("document.querySelector('[data-learning-app]')?.getAttribute('aria-busy')==='false'")
        page.locator(".learning-top-actions").get_by_role("button", name="课程资料", exact=True).click()
        dialog = page.get_by_role("dialog", name="学习目标与课程资料")
        dialog.locator("#research-goal").wait_for()
        page.wait_for_timeout(1200)
        checks["goal_entry_without_upload"] = dialog.locator("#research-goal").count() == 1
        checks["research_history_restored"] = dialog.get_by_text("查看搜集与审查记录", exact=True).is_visible()
        checks["source_review_visible"] = dialog.get_by_text("课程资料与评分", exact=True).is_visible()
        page.screenshot(path=str(args.artifacts / "联网课程与审查结果.png"), full_page=True)
        dialog.get_by_role("button", name="查看知识图谱与认知状态 →").click()
        panel = page.get_by_role("region", name="知识图谱探索器")
        panel.locator(".kg-node").first.wait_for()
        checks["generated_graph_visible"] = panel.locator(".kg-node").count() >= 6
        page.screenshot(path=str(args.artifacts / "自动生成知识图谱.png"), full_page=True)
        panel.get_by_role("button", name="学生画像", exact=True).click()
        checks["unassessed_cognition_visible"] = "待评估" in panel.inner_text()
        page.screenshot(path=str(args.artifacts / "认知状态待评估.png"), full_page=True)
        checks["no_browser_errors"] = not errors
        checks["no_mutations"] = not blocked
        context.close()
        browser.close()
    result = {"course_id": args.course_id, "checks": checks, "errors": errors, "blocked_mutations": blocked,
              "passed": all(checks.values())}
    (args.artifacts / "浏览器验收.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return result["passed"]


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
