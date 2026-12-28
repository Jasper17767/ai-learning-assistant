import argparse
import hashlib
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.agents import run_workflow
from app.course_material import course_material, prerequisite_order
from app.learning import graph
from app.model import completion, model_context, reply_metrics


SOURCES = {
    "autograd": "https://raw.githubusercontent.com/pytorch/tutorials/main/beginner_source/basics/autogradqs_tutorial.py",
    "optimization": "https://raw.githubusercontent.com/pytorch/tutorials/main/beginner_source/basics/optimization_tutorial.py",
    "lenet": "https://raw.githubusercontent.com/d2l-ai/d2l-en/master/chapter_convolutional-neural-networks/lenet.md",
    "dropout": "https://raw.githubusercontent.com/d2l-ai/d2l-en/master/chapter_multilayer-perceptrons/dropout.md",
}


def download(pair):
    name, url = pair
    cache = Path("data/knowledge-source-cache")
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / (name + ".txt")
    if cached.exists():
        raw = cached.read_bytes()
        return {"name": name, "url": url, "sha256": hashlib.sha256(raw).hexdigest(), "text": raw.decode("utf-8")}
    alternatives = [url, url.replace("https://raw.githubusercontent.com/pytorch/tutorials/main/", "https://cdn.jsdelivr.net/gh/pytorch/tutorials@main/").replace(
        "https://raw.githubusercontent.com/d2l-ai/d2l-en/master/", "https://cdn.jsdelivr.net/gh/d2l-ai/d2l-en@master/")]
    for attempt, address in enumerate(alternatives):
        try:
            with urlopen(Request(address, headers={"User-Agent": "LearningGraphValidation/1.0"}), timeout=12) as response:
                raw = response.read()
            cached.write_bytes(raw)
            return {"name": name, "url": url, "sha256": hashlib.sha256(raw).hexdigest(),
                    "text": raw.decode("utf-8")}
        except Exception:
            if attempt == len(alternatives) - 1:
                raise


def evaluate(output):
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        documents = list(pool.map(download, SOURCES.items()))
    sources = []
    for document in documents:
        paragraphs = document["text"].split("\n\n")
        for paragraph in paragraphs:
            text = "\n".join(line.removeprefix("# ") for line in paragraph.splitlines()).strip()
            if len(text) < 60 or text.startswith(("```", "..", "%%")):
                continue
            for offset in range(0, len(text), 1000):
                sources.append({"id": len(sources) + 1, "section": document["name"], "text": text[offset:offset+1000]})
    model_outputs = []
    def measured_model(*args, **kwargs):
        raw = "".join(completion(*args, **kwargs))
        model_outputs.append(raw)
        response_cache = Path("data/knowledge-model-responses")
        response_cache.mkdir(parents=True, exist_ok=True)
        (response_cache / (str(len(model_outputs)) + ".json")).write_text(raw, encoding="utf-8")
        yield raw
    with model_context():
        run = run_workflow("material", model=measured_model, course="神经网络训练与卷积网络", document_id=1,
                           sources=sources, learner_evidence={})
        metrics = reply_metrics()
    material = run["data"].get("material")
    if material:
        material = course_material([{"material": {"status": "ready", **material}}])
    result = {"sources": [{key: value for key, value in document.items() if key != "text"} for document in documents],
              "metrics": metrics, "trace": run["trace"], "material": material,
              "output_lengths": [len(raw) for raw in model_outputs],
              "elapsed_seconds": round(perf_counter()-started, 2)}
    if not material:
        result["diagnostics"] = [raw[-1000:] for raw in model_outputs]
    if material:
        nodes, edges = material["knowledge"]["nodes"], material["knowledge"]["edges"]
        by_label = {node["label"]: node["id"] for node in nodes}
        order = prerequisite_order(list(by_label.values()), edges)
        positions = {key: index for index, key in enumerate(order)}
        expected = ["损失函数", "反向传播", "梯度", "卷积层", "卷积神经网络", "Dropout", "过拟合"]
        critical = [("损失函数", "反向传播"), ("梯度", "反向传播"), ("过拟合", "Dropout")]
        prerequisite_pairs = {(edge["from"], edge["to"]) for edge in edges if edge["type"] == "prerequisite"}
        profile = graph([], [], [], [], material)
        lesson_positions = {lesson["id"]: index for index, lesson in enumerate(material["plan"]["nodes"])}
        checks = {
            "core_coverage": all(label in by_label for label in expected),
            "no_duplicate_labels": len(by_label) == len(nodes),
            "no_task_nodes": all(node.get("kind") not in {"task", "implementation"} for node in nodes),
            "no_api_or_loop_nodes": all(not re.search(r"[a-zA-Z_]\w*\.\w+|requires_grad|grad_fn|\w+\(\)|(?:训练|测试|优化).*循环|实现$|梯度清零|参数更新步骤|反向传播调用|梯度.*属性", node["label"]) for node in nodes),
            "sources_valid": all(ref["chunk"] in {source["id"] for source in sources} for node in nodes for ref in node["sources"]),
            "critical_dependencies": all((by_label.get(left), by_label.get(right)) in prerequisite_pairs for left, right in critical),
            "acyclic_and_ordered": all(positions[left] < positions[right] for left, right in prerequisite_pairs),
            "accuracy_not_prerequisite_for_convolution": (by_label.get("分类准确率"), by_label.get("卷积层")) not in prerequisite_pairs,
            "unknown_mastery_not_zero": all(node["mastery"] is None and node["cognitive_state"] == "unassessed" for node in profile["nodes"] if node["type"] == "topic"),
            "lessons_published": bool(lesson_positions),
            "lesson_dependencies_ordered": all(lesson_positions[edge["from"]] < lesson_positions[edge["to"]]
                for edge in material["plan"]["edges"] if edge["type"] == "prerequisite"),
            "all_concepts_taught": {edge["to"] for edge in material["plan"]["edges"] if edge["type"] == "teaches"} == set(by_label.values()),
        }
        result["checks"] = checks
        result["passed"] = all(checks.values())
    else:
        result["passed"] = False
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "checks": result.get("checks"), "report": str(output)}, ensure_ascii=False))
    return result["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("evaluation/knowledge-validation.json"))
    sys.exit(0 if evaluate(parser.parse_args().output) else 1)
