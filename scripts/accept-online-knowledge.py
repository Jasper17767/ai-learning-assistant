import argparse
import hashlib
import json
import secrets
import sys
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
CASES = [
    {"name": "PyTorch手写数字识别", "goal": "我已会Python基础，希望用PyTorch完成小样本手写数字识别项目。需要理解张量、训练验证测试划分、前向传播、损失函数、梯度、反向传播、梯度下降、卷积网络、过拟合与评价，提交可运行代码和实验分析，能独立解释损失如何影响参数更新。范围限定入门级，不要求高级架构。"},
    {"name": "鸢尾花分类", "goal": "我已会Python基础，希望用scikit-learn完成鸢尾花分类项目。学习特征与标签、训练测试划分、分类、决策树、过拟合、交叉验证和分类评价，避免数据泄漏，提交训练预测代码和评价报告，能解释为何不能用测试集调参。范围限定入门监督分类。"},
    {"name": "房价回归", "goal": "我已会Python基础，希望用scikit-learn完成一个房价预测回归项目。理解数值特征与连续目标、数据划分、线性回归、均方误差、特征标准化、数据泄漏、过拟合和交叉验证，提交模型比较实验与结果分析。范围限定入门线性模型，不涉及深度学习。"},
    {"name": "文本分类", "goal": "我已会Python基础，希望用scikit-learn完成短文本分类项目，理解文本分词、词袋、TF-IDF、稀疏特征、监督分类、训练测试划分、数据泄漏、精确率召回率和F1，使用流水线提交训练评价代码，并解释为什么词表和IDF只能在训练集拟合。范围限定传统文本分类。"},
    {"name": "FastAPI任务管理", "goal": "我已会Python基础，希望使用FastAPI和SQLite完成任务管理REST API项目，理解HTTP请求方法与状态码、路由、请求数据校验、关系数据模型、主键、数据库会话、事务与CRUD，提交新增查询更新删除接口和接口测试，能解释输入校验及提交事务的作用。范围限定本地单用户教学原型。"},
]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def execute(args):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"cases": CASES, "threshold": 95, "comparison": ">=", "required_passes": 5, "reviews_per_graph": 5,
                "github_examples_policy": "first_wait_second_limit_use_one",
                "policy": "保存全部尝试；不得删除失败以冒充五次通过；程序修复后的完整复验另行标注批次。"}
    manifest["cases_sha256"] = hashlib.sha256(json.dumps(CASES, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    manifest_path = args.output / "验收任务与固定标准.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("验收任务已冻结，不允许覆盖不同标准")
    if not manifest_path.exists():
        write(manifest_path, manifest)
    session = requests.Session()
    account_path = ROOT / "data" / "online-acceptance-account.json"
    if account_path.exists():
        account = json.loads(account_path.read_text(encoding="utf-8"))
        response = session.post(args.base + "/api/auth/login", json=account, timeout=30)
    else:
        account = {"username": "online_acceptance_" + str(int(time.time())), "password": secrets.token_urlsafe(24)}
        response = session.post(args.base + "/api/auth/register", json=account, timeout=30)
        response.raise_for_status()
        account_path.parent.mkdir(parents=True, exist_ok=True)
        write(account_path, account)
    response.raise_for_status()
    session.headers["Authorization"] = "Bearer " + response.json()["data"]["token"]

    def api(path, method="GET", **kwargs):
        response = session.request(method, args.base + "/api" + path, timeout=40, **kwargs)
        response.raise_for_status()
        return response.json()["data"]

    results = []
    indices = [args.case - 1] if args.case else list(range(5))
    for index in indices:
        case = CASES[index]
        course = api("/courses", "POST", json={"content": f"联网验收{index + 1}：{case['name']}"})
        base = f"/courses/{course['id']}"
        job = api(base + "/research", "POST", json={"goal": case["goal"]})
        state = {"case": index + 1, "goal": case["goal"], "course_id": course["id"], "job_id": job["id"]}
        write(args.output / f"第{index + 1}次-任务.json", state)
        started, previous = time.monotonic(), ""
        while job["status"] not in {"ready", "failed", "interrupted"}:
            if time.monotonic() - started > 2400:
                raise TimeoutError("任务超过40分钟，保留任务编号供后续查询")
            time.sleep(2)
            job = api(base + f"/research/{job['id']}")
            message = job["message"]
            if message != previous:
                print(json.dumps({"case": index + 1, "status": job["status"], "message": message,
                                  "seconds": job["elapsed_seconds"]}, ensure_ascii=False), flush=True)
                previous = message
        full = api(base + f"/research/{job['id']}?full=true")
        material, profile = api(base + "/material"), api(f"/graphs/profile/{course['id']}")
        evaluation = full.get("evaluation", {})
        checks = {"published": job["status"] == "ready", "minimum_score_at_least_95": evaluation.get("score", 0) >= 95,
                  "semantic_and_structural_pass": evaluation.get("passed") is True,
                  "five_reviews_of_same_candidate": len(evaluation.get("reviews", [])) == 5 and
                    len({row.get("candidate_sha256") for row in evaluation.get("reviews", [])}) == 1,
                  "github_example_policy": len(full.get("code_examples", {}).get("accepted", [])) == 2 or
                    (len(full.get("code_examples", {}).get("accepted", [])) == 1 and
                     full["code_examples"].get("mode") == "single_rate_limited"),
                  "every_block_researched": bool(full.get("block_research")) and
                    len(full["block_research"]) == len(full.get("code_workflow", {}).get("blocks", [])) and
                    all(row.get("urls") and len(row.get("queries", [])) >= 2 for row in full["block_research"]),
                  "profile_unknown_without_evidence": bool(material["knowledge"]["nodes"]) and all(node["mastery"] is None and node["cognitive_state"] == "unassessed" for node in profile["nodes"] if node["type"] == "topic"),
                  "usage_disclosed": isinstance(full.get("metrics", {}).get("usage_complete"), bool) and "known_total_tokens" in full.get("metrics", {})}
        result = {**state, "name": case["name"], "passed": all(checks.values()), "score": evaluation.get("score"),
                  "checks": checks, "job": full, "material": material, "profile": profile}
        write(args.output / f"第{index + 1}次-完整记录.json", result)
        results.append({key: result[key] for key in ("case", "name", "course_id", "job_id", "passed", "score", "checks")})
        all_results = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(args.output.glob("第*次-完整记录.json"))]
        summarized = [{key: entry[key] for key in ("case", "name", "course_id", "job_id", "passed", "score", "checks")} for entry in all_results]
        summary_path = args.output / ("验收汇总-" + str(index + 1) + ".tmp")
        write(summary_path, {"results": summarized, "all_five_passed": len(summarized) == 5 and all(entry["passed"] for entry in summarized)})
        summary_path.replace(args.output / "验收汇总.json")
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    return all(result["passed"] for result in results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--case", type=int, choices=range(1, 6))
    parser.add_argument("--output", type=Path, required=True)
    sys.exit(0 if execute(parser.parse_args()) else 1)
