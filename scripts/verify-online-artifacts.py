import argparse
import hashlib
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(args.directory.glob("第*次-完整记录.json"))]
    builds = {record["job"].get("code_fingerprint") for record in records}
    rows = []
    for record in records:
        job = record["job"]
        pages = {page["url"]: page for page in job["sources"]}
        final = job["attempts"][-1]
        code_first = bool(job.get("code_workflow"))
        chunks = job.get("evidence_chunks", []) if code_first else final["chunks"]
        for example in job.get("code_examples", {}).get("accepted", []):
            for file in example["files"]:
                pages[file["url"]] = {"text": file["content"], "sha256": file["sha256"]}
        nodes = record["material"]["knowledge"]["nodes"]
        edges = record["material"]["knowledge"]["edges"]
        checks = {"all_original_excerpts_exact": all(chunk["snippet"] in pages[chunk["url"]]["text"] for chunk in chunks),
                  "original_page_hashes_match": all(chunk["source_sha256"] == pages[chunk["url"]]["sha256"] for chunk in chunks),
                  "published_matches_final_reviewed_graph": final["material"]["knowledge"]["nodes"] == nodes,
                  "two_real_prerequisites": sum(edge["type"] == "prerequisite" for edge in edges) >= 2,
                  "all_new_concepts_unassessed": len([node for node in record["profile"]["nodes"] if node["type"] == "topic" and node["mastery"] is None and node["cognitive_state"] == "unassessed"]) == len(nodes),
                  "source_admission_passed": (bool(job.get("block_research")) and all(row.get("urls") for row in job["block_research"]))
                      if code_first else job["source_review"]["score"] > 95 and job["source_review"]["passed"],
                  "graph_at_least_95": job["evaluation"]["score"] >= 95 and job["evaluation"]["passed"],
                  "no_credential_in_artifact": not re.search(r"sk-[0-9a-f]{24,}", json.dumps(record, ensure_ascii=False))}
        if code_first:
            reviews = job["evaluation"].get("reviews", [])
            checks["five_frozen_reviews"] = len(reviews) == 5 and len({row.get("candidate_sha256") for row in reviews}) == 1
            checks["score_is_minimum"] = bool(reviews) and job["evaluation"]["score"] == min(row["score"] for row in reviews)
            checks["review_evidence_exact"] = bool(reviews) and all(
                dimension.get("evidence") and all(1 <= evidence["chunk"] <= len(chunks) and
                    evidence["quote"] in chunks[evidence["chunk"]-1]["snippet"] for evidence in dimension["evidence"])
                for review in reviews for dimension in review["semantic"]["dimensions"])
        rows.append({"case": record["case"], "score": record["score"], "checks": checks, "passed": all(checks.values())})
    code_files = ("project_path.py", "code_research.py", "graph_pipeline.py", "model.py", "online_api.py", "online_learning.py", "web_sources.py", "knowledge_quality.py", "course_material.py", "learning.py", "prompt_policy.py", "knowledge_data/concept_ontology.json")
    root = Path(__file__).resolve().parents[1]
    code_hash = hashlib.sha256(b"".join((root / "app" / name).read_bytes() for name in code_files)).hexdigest()
    result = {"results": rows, "same_running_and_current_build": builds == {code_hash}, "code_fingerprint": code_hash,
              "passed": len(rows) == 5 and all(row["passed"] for row in rows) and builds == {code_hash}}
    (args.directory / "证据完整性与构建一致性核验.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
