import json

from app.agents import run_workflow


def course_fixture():
    return {
        "knowledge": {
            "nodes": [
                {"id": "concept:base", "label": "比较操作", "summary": "比较两个值",
                 "aliases": [], "sources": [{"document_id": 1, "chunk": 1}]},
                {"id": "concept:merge", "label": "归并排序", "summary": "分解后合并",
                 "aliases": ["合卡步骤"], "sources": [{"document_id": 1, "chunk": 2}]},
            ],
            "edges": [{"from": "concept:base", "to": "concept:merge", "type": "prerequisite"}],
        }
    }


def profile_fixture():
    return {
        "version": 3,
        "nodes": [
            {"id": "concept:base", "concept_id": "concept:base", "label": "比较操作",
             "type": "topic", "mastery": 100, "evidence_count": 1},
            {"id": "concept:merge", "concept_id": "concept:merge", "label": "归并排序",
             "type": "topic", "mastery": None, "evidence_count": 0},
        ],
        "preferences": {"peer": 1.0},
        "behavior": {"attempts": 1},
    }


def test_goal_workflow_hands_off_through_agents_and_keeps_prerequisites():
    run = run_workflow(
        "goal",
        goal="归并排序",
        material=course_fixture(),
        profile=profile_fixture(),
        refs=[{"document_id": 1, "chunk": 2, "section": "归并排序", "snippet": "归并排序分解后合并。"}],
    )

    names = [item["agent"] for item in run["trace"]]
    assert names == [
        "learner_profiler", "skill_identifier", "path_scheduler",
        "learner_simulator", "path_validator",
    ]
    assert [node["label"] for node in run["data"]["nodes"]] == ["比较操作", "归并排序"]
    assert run["data"]["edges"][0] == {
        "from": 1, "to": 2, "type": "prerequisite",
    }


def test_challenger_agent_keeps_cognitive_friction_without_answering():
    run = run_workflow(
        "dialogue", mode="teach", role="challenger", role_turns=2,
        refs=[], instruction=None, context={}, fallback="什么证据支持这个结论？",
    )

    assert run["data"]["response"].endswith("？")
    assert "答案" not in run["data"]["response"]
    assert [item["agent"] for item in run["trace"]] == [
        "dialogue_router", "pedagogical_role", "response_generator", "response_verifier",
    ]


def test_model_output_is_schema_checked_before_path_is_accepted():
    def model(instruction, context, **kwargs):
        if "学习路径调度" in instruction:
            yield '{"order":[2,1]}'
        elif "学习者模拟" in instruction:
            yield '{"order":[2,1],"difficulty":"moderate","recommendation":"more practice"}'
        else:
            yield "{}"

    run = run_workflow(
        "goal", model=model, goal="归并排序", material=course_fixture(),
        profile=profile_fixture(),
        refs=[{"document_id": 1, "chunk": 2, "section": "归并排序", "snippet": "归并排序分解后合并。"}],
    )

    # The model proposes the wrong direction, but the graph validator restores
    # the prerequisite order before the result reaches the API.
    assert run["data"]["order"] == [1, 2]
    assert any(item["status"] == "model" for item in run["trace"])


def test_content_retries_wrong_section_citation_and_hands_validated_draft_to_editor():
    original = {"document_id": 1, "chunk": 1, "section": "基础", "snippet": "先比较两个值。"}
    practice = {"document_id": 1, "chunk": 2, "section": "实践", "snippet": "依次合并子序列。"}
    attempts = []

    def model(instruction, context, **kwargs):
        if "内容探索" in instruction:
            output = {"concepts": "基础", "practice": "实践", "strategies": "基础"}
        elif "分节起草" in instruction:
            attempts.append(context)
            output = {"concepts": "先比较 [1]", "practice": "依次合并 [1]", "strategies": "对照步骤 [1]"}
            if len(attempts) == 2:
                output["practice"] = "依次合并 [2]"
        elif "学习者模拟" in instruction:
            assert context["draft"]["practice"] == "依次合并 [2]"
            output = {"recommendation": "增加动手检查"}
        else:
            assert "内容整合" in instruction
            assert context["simulated_feedback"] == "增加动手检查"
            output = {"content": "先比较 [1]，再合并 [2]。", "checkpoint": "下一步应取哪个元素？"}
        yield json.dumps(output)

    run = run_workflow("content", model=model, retrieve=lambda q: [practice if q == "实践" else original],
                       profile=profile_fixture(), concept_id="concept:merge", refs=[original],
                       topic="归并排序", goal="学习排序", action="讲解", learning_task=None, lesson=None)

    assert attempts[0]["allowed_citation_ids"]["practice"] == [2]
    assert attempts[1]["sections_to_check"] == ["practice"]
    assert run["data"]["result"] == "先比较 [1]，再合并 [2]。"
    assert run["data"]["sources"][1] == practice
