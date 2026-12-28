import argparse
import html
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(args.directory.glob("第*次-完整记录.json"))]
    if not records:
        raise ValueError("没有真实验收记录")
    escape = lambda value: html.escape(str(value))
    passed = len(records) == 5 and all(record["passed"] for record in records)
    builds = {record["job"].get("code_fingerprint") for record in records}
    standards = {record["job"].get("standard") for record in records}
    same_build = len(builds) == 1 and None not in builds
    if passed and not same_build:
        raise ValueError("五次验收必须来自同一构建，当前记录不满足")
    cards = []
    for record in records:
        job = record["job"]
        evaluation = job.get("evaluation", {})
        source_review = job.get("source_review", {})
        nodes, edges = record["material"]["knowledge"]["nodes"], record["material"]["knowledge"]["edges"]
        labels = {node["id"]: node["label"] for node in nodes}
        dimensions = "".join(f"<tr><td>{escape(item['name'])}</td><td>{item['points']}</td><td>{escape(item['reason'])}</td></tr>" for item in evaluation.get("semantic", {}).get("dimensions", []))
        citations = "".join(f"<li><a href='{escape(source['url'])}'>{escape(source['title'])}</a> · 专题质量 {source['score']} 分<br><small>{escape(source['rationale'])}</small></li>" for source in source_review.get("accepted", []))
        concepts = "".join(f"<tr><td>{escape(node['label'])}</td><td>{escape(node['summary'])}</td><td>待评估 · null</td></tr>" for node in nodes)
        relations = "".join(f"<tr><td>{escape(labels[edge['from']])}</td><td>{escape(edge['type'])}</td><td>{escape(labels[edge['to']])}</td><td>{escape(edge['reason'])}</td></tr>" for edge in edges)
        attempts = "".join(f"<li>第{attempt['attempt']}轮：资料 {attempt.get('source_review',{}).get('score','未评分')}；图谱 {attempt.get('evaluation',{}).get('score','未完成评分')}；{escape(attempt.get('error') or ('通过' if attempt.get('evaluation',{}).get('passed') else '修复后重检'))}</li>" for attempt in job.get("attempts", []))
        checks = "".join(f"<li>{escape(name)}：{'通过' if value else '未通过'}</li>" for name, value in record["checks"].items())
        filename = f"第{record['case']}次-完整记录.json"
        cards.append(f"<article id='case-{record['case']}'><header><span>实验 {record['case']}</span><h2>{escape(record['name'])}</h2><strong>{record.get('score','未评分')} / 100 · {'通过' if record['passed'] else '未通过'}</strong></header><p>{escape(record['goal'])}</p><p>课程ID {record['course_id']} · 任务ID {record['job_id']} · 模型 {escape(job['model'])} · {job['elapsed_seconds']} 秒 · {job.get('metrics',{}).get('total_tokens','用量不完整')} Token · {len(nodes)} 个概念 / {len(edges)} 条关系</p><p>课程资料整体评分 {source_review.get('score','未评分')} / 100；结构、来源与认知初始化 {evaluation.get('structural',{}).get('score','未评分')} / 30。</p><details><summary>完整评分及硬检查</summary><table><thead><tr><th>维度</th><th>得分</th><th>评判依据</th></tr></thead><tbody>{dimensions}</tbody></table><ul>{checks}</ul></details><details><summary>实际采用资料</summary><ol>{citations}</ol></details><details><summary>各轮生成与修复记录</summary><ol>{attempts}</ol></details><details><summary>图谱概念与认知状态</summary><table><thead><tr><th>概念</th><th>定义</th><th>认知状态</th></tr></thead><tbody>{concepts}</tbody></table></details><details><summary>全部关系与解释</summary><table><thead><tr><th>起点</th><th>关系</th><th>终点</th><th>依据</th></tr></thead><tbody>{relations}</tbody></table></details><p><a href='{escape(filename)}'>完整执行、原文、图谱、画像与评判JSON</a></p></article>")
    document = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>联网课程与图谱五次验收</title><style>body{margin:0;background:#f5f6f8;color:#172337;font:15px/1.75 'Microsoft YaHei',sans-serif}main{max-width:1120px;margin:auto;padding:40px 24px}h1{font-size:30px;margin:8px 0}h2{margin:4px 0;font-size:22px}a{color:#294fb8}article,.intro{background:white;padding:24px 28px;margin:24px 0;border:1px solid #dce1e9;border-radius:12px}header{border-bottom:1px solid #dce1e9;padding-bottom:14px}header span,small{color:#586579}header strong{display:block;color:#234f76;font-size:20px}details{margin:12px 0}summary{font-weight:600;cursor:pointer;padding:8px 0}table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;vertical-align:top;border-bottom:1px solid #e0e5ed;padding:10px}th{background:#f3f5f9}li{margin:8px 0}nav{display:flex;gap:16px;flex-wrap:wrap}.status{font-size:22px;font-weight:700}footer{color:#586579}</style><main>"""
    document += f"<p>智学助手 · 真实HTTP验收</p><h1>学习目标 → 联网资料 → 知识图谱</h1><p class='status'>{'五次全部通过' if passed else '尚未满足五次全部通过'}</p><div class='intro'><p>固定任务包括手写数字识别、鸢尾花分类、房价回归、文本分类及任务管理API。当前标准要求每个候选图谱五次评分最低分达到95，并满足全部硬检查；存在关键缺陷仍不通过。历史批次以各自冻结标准为准。</p><p>评分版本 {escape(', '.join(sorted(standards)))}；同一运行构建：{'是' if same_build else '否或未记录'}。代码SHA-256：<small>{escape(', '.join(str(value) for value in builds))}</small>。</p><p>本页展示本批次全部结果，不删除失败。更早的开发诊断与修复批次保留在同级目录。结构、来源和认知初始化为程序检查，其余为同一DeepSeek Flash服务独立请求的语义审查，不能当作独立专家评审。</p><p>part_of：部分→整体；is_a：具体→一般；prerequisite：基础→后续；related：相关。无个人作答时所有认知状态应为待评估、掌握度为null，这项检查不证明真实认知诊断或学习增益。</p><nav>"
    document += "".join(f"<a href='#case-{record['case']}'>{escape(record['name'])}</a>" for record in records) + "</nav></div>"
    document += "".join(cards) + "<footer>来源：运行中的本地应用HTTP响应、实际网页抓取与模型usage；完整数据以各次JSON记录为准。密钥不写入本报告。</footer></main></html>"
    output = args.directory / "联网课程与图谱五次验收报告.html"
    output.write_text(document, encoding="utf-8")
    print(json.dumps({"report": str(output), "all_five_passed": passed}, ensure_ascii=False))


if __name__ == "__main__":
    main()
