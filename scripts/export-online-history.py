import argparse
import json
import sqlite3
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    account = json.loads((root / "data/online-acceptance-account.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(root / "data/learning.sqlite3") as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("SELECT items.* FROM items JOIN users ON users.id=items.uid WHERE users.name=? AND items.kind='research_run' ORDER BY items.id",
                                  (account["username"],)).fetchall()
    entries = []
    for row in rows:
        job = {**json.loads(row["body"]), "id": row["id"], "course_id": row["course"]}
        filename = f"任务{row['id']}-完整执行记录.json"
        (args.output / filename).write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        entries.append({"id": row["id"], "course_id": row["course"], "goal": job["goal"], "status": job["status"],
                        "score": job.get("evaluation", {}).get("score"), "standard": job.get("standard"),
                        "code_fingerprint": job.get("code_fingerprint"), "file": filename})
    (args.output / "全部诊断与验收索引.json").write_text(json.dumps({"runs": entries,
        "note": "包括开发诊断、不合格、中断及成功任务，不删除或用高分任务替代失败。最终验收以同批次五项汇总为准。"}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"exported_runs": len(entries), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
