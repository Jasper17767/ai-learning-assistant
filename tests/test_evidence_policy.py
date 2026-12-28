import time
from app.evidence_policy import summarize_evidence
from app.learning import graph, objective
from app.agents import run_workflow
from app.course_material import Knowledge, build_knowledge
from app.knowledge_quality import grounded_definition, refine_knowledge


def record(event, score, kind="explanation", answer=None, days=0):
    return {"event_id": event, "created": int(time.time())-days*86400, "origin": "dialogue",
            "score": score, "evidence_kind": kind, "quote": answer or f"独立表达{event}",
            "answer": answer or f"独立表达{event}", "citations": [{"document_id": 1,"chunk":1}]}


def test_source_lookup_cannot_create_mastery_even_with_perfect_repeated_scores():
    records=[{**record(i,100,"source_lookup"),"mastery_eligible":False} for i in range(3)]
    state=summarize_evidence(records)
    assert state["mastery"] is None and state["cognitive_state"]=="unassessed"
    assert all(row["exclusion_reason"]=="not_concept_evidence" for row in state["evidence_history"])


def test_duplicate_high_answers_and_single_explanation_are_only_limited_evidence():
    state=summarize_evidence([record(1,95,answer="同一段独立解释"),record(2,100,answer="同一段独立解释。")])
    assert state["mastery"]==95 and state["evidence_count"]==1
    assert state["cognitive_state"]=="developing" and state["evidence_strength"]=="limited"


def test_two_independent_explanations_and_transfer_support_mastery_but_recent_error_revokes_it():
    records=[record(1,90),record(2,95,"transfer")]
    assert summarize_evidence(records)["cognitive_state"]=="mastered"
    revised=summarize_evidence(records+[record(3,20,"misconception")])
    assert revised["cognitive_state"]=="needs_review" and revised["evidence_conflict"]


def test_stale_and_unscored_evidence_are_auditable_not_zero_scores():
    state=summarize_evidence([record(1,99,days=31),{**record(2,90),"score":None}])
    assert state["mastery"] is None
    assert {r["exclusion_reason"] for r in state["evidence_history"]}=={"stale","unscored"}


def test_legacy_objective_scores_are_excluded_without_mutating_attempts():
    material={"knowledge":{"nodes":[{"id":"c","label":"Dropout","sources":[],"aliases":[]}],"edges":[]},"advice":{}}
    attempt={"id":1,"created":int(time.time()),"topic":"Dropout","concept_id":"c","answer":"0","score":100,"grading":"objective"}
    state=next(n for n in graph([attempt],[],[],[],material)["nodes"] if n["type"]=="topic")
    assert state["mastery"] is None and state["assessment"] is None
    assert attempt["score"]==100


def test_objective_sentence_must_match_the_actual_target_concept():
    refs=[{"document":"原理","section":"训练","snippet":"梯度下降使用梯度更新参数。Dropout 在训练时随机屏蔽表示并缩放。"}]
    item=objective(refs,"A",{"label":"Dropout","aliases":[]})
    assert "Dropout 在训练时" in item["stem"] and "梯度下降使用" not in item["stem"]
    assert not item["mastery_eligible"]


def test_failed_dialogue_assessor_is_explicit_and_retries_once_without_inventing_scores():
    calls=[]
    def broken(*args,**kwargs):
        calls.append(1)
        yield '{"broken":true}'
    result=run_workflow("assessment",model=broken,answer="我认为该概念的因果关系相反。",
                        candidates=[{"id":"c","label":"概念","summary":"定义","refs":[]}])
    assert len(calls)==2 and result["data"]["observations"]==[]
    assert result["data"]["assessment_status"]=="unavailable"


def test_specialization_and_composition_are_separate_and_no_forced_overfit_to_generalization():
    labels=["损失函数","交叉熵损失","过拟合","泛化能力"]
    source=[{"id":1,"text":"损失函数是优化目标。交叉熵损失是一种损失函数。过拟合影响泛化能力，泛化表示未见数据的表现。"}]
    output=Knowledge(concepts=[{"id":str(i),"label":label,"summary":label,"sources":[1]} for i,label in enumerate(labels)],
                     relations=[{"source":"0","target":"1","type":"contains","sources":[1]}])
    refined,_=refine_knowledge(output,source)
    nodes,edges=build_knowledge(refined,1,source)
    names={n["id"]:n["label"] for n in nodes.values()}
    typed={(names[e["from"]],names[e["to"]],e["type"]) for e in edges}
    assert ("交叉熵损失","损失函数","is_a") in typed
    assert ("交叉熵损失","损失函数","part_of") not in typed
    assert ("过拟合","泛化能力","prerequisite") not in typed


def test_recovered_definition_is_local_and_bare_mentions_are_not_teaching_evidence():
    text = "## 核心知识\n损失函数比较预测与目标；分类准确率是预测标签正确的比例。梯度是局部变化率。"
    assert grounded_definition(text, ("分类准确率", "accuracy")) == "分类准确率是预测标签正确的比例。"
    assert grounded_definition("后续课程还会介绍反向传播、损失函数、梯度。", ("梯度",)) is None


def test_guided_dimensions_from_one_turn_cannot_count_as_independent_events(monkeypatch):
    from app import main
    base={"created":int(time.time()),"concept_id":"c","event_id":10,"score":90,
          "source":"dialogue","session_id":2,"reason":"解释正确","citations":[]}
    rows={"guided_turn":[{"id":10,"student_text":"我的完整独立解释和应用"}],"learning_evidence":[
        {**base,"id":11,"dimension":"concept","quote":"独立解释"},
        {**base,"id":12,"dimension":"application","quote":"应用"}]}
    monkeypatch.setattr(main,"items",lambda c,u,k,cid:rows.get(k,[]))
    attempts,messages,activities,checkpoints=main.learning_events(None,1,2)
    material={"knowledge":{"nodes":[{"id":"c","label":"概念","sources":[],"aliases":[]}],"edges":[]},"advice":{}}
    node=next(n for n in graph(attempts,messages,activities,checkpoints,material)["nodes"] if n["type"]=="topic")
    assert node["evidence_count"]==1 and node["cognitive_state"]=="developing"


def test_personalized_active_question_preserves_all_reading_block_objectives():
    from app.guided import personalize_checkpoint
    ref={"document_id":1,"chunk":1,"document":"课程","section":"比较与排序",
         "snippet":"比较操作判断大小。归并排序合并有序部分。"}
    concepts={key:{"id":key,"label":label,"sources":[ref],"aliases":[]} for key,label in
              [("a","比较操作"),("b","归并排序")]}
    block={"id":"block","title":"比较与排序","concept_ids":["a","b"],"citations":[ref]}
    personalize_checkpoint(block,concepts,{}, {(1,1):ref},set(),[],{},{},{(1,1):ref})
    assert all(c["label"] in block["objective"] for c in concepts.values())
    assert {q["concept_id"] for q in block["questions"]}=={"a","b"}


def test_independent_review_can_reject_a_fluent_but_wrong_numeric_assessment():
    import json
    calls=[]
    answer="SGD更新应当加梯度，所以新参数等于负0.4。"
    def model(instruction, context, **kwargs):
        calls.append(instruction)
        reviewed="独立复核" in instruction
        yield json.dumps({"observations":[{"candidate":1,"score":10 if reviewed else 95,
            "quote":answer,"feedback":"下降应减去梯度。" if reviewed else "计算正确。",
            "next_step":"核对更新符号。","evidence_kind":"misconception" if reviewed else "application"}]})
    result=run_workflow("assessment",model=model,answer=answer,
                        candidates=[{"id":"c","label":"SGD","summary":"沿负梯度更新","refs":[]}])
    assert len(calls)==2
    assert result["data"]["observations"][0]["score"]==10


def test_independent_review_failure_cannot_publish_provisional_high_scores():
    import json
    calls=[]
    def model(*args,**kwargs):
        calls.append(1)
        if len(calls)==1:
            yield json.dumps({"observations":[{"candidate":1,"score":99,"quote":"我的独立概念解释",
                            "feedback":"正确。","next_step":"迁移。"}]})
        else:
            yield '{}'
    result=run_workflow("assessment",model=model,answer="我的独立概念解释",
                        candidates=[{"id":"c","label":"概念","summary":"定义","refs":[]}])
    assert result["data"]["observations"]==[] and result["data"]["assessment_status"]=="unavailable"


def test_known_composition_and_specialization_directions_normalize_without_a_cycle():
    labels=["卷积神经网络","卷积层","损失函数","交叉熵损失"]
    raw=Knowledge(concepts=[{"id":str(i),"label":label,"summary":label,"sources":[1]} for i,label in enumerate(labels)],
        relations=[{"source":"1","target":"0","type":"contains","sources":[1]},
                   {"source":"2","target":"3","type":"is_a","sources":[1]}])
    refined,_=refine_knowledge(raw,[{"id":1,"text":"卷积神经网络含卷积层。交叉熵损失是损失函数的一种。"}])
    nodes,edges=build_knowledge(refined,1,[{"id":1,"text":"正文"}])
    names={n["id"]:n["label"] for n in nodes.values()}
    assert ("卷积层","卷积神经网络","part_of") in {(names[e["from"]],names[e["to"]],e["type"]) for e in edges}
    assert ("交叉熵损失","损失函数","is_a") in {(names[e["from"]],names[e["to"]],e["type"]) for e in edges}


def test_invalid_reviewed_composition_is_repaired_once_or_fails_closed():
    import json
    for repair_succeeds in (True,False):
        calls=[]
        concepts=[{"id":c,"label":label,"summary":label+"的含义","sources":[1]}
                  for c,label in [("a","概念甲"),("b","概念乙")]]
        cycle=[{"source":a,"target":b,"type":"contains","reason":"结构组成","sources":[1]}
               for a,b in [("a","b"),("b","a")]]
        def model(instruction,context,**kwargs):
            calls.append(instruction)
            if "教案设计" in instruction:
                yield json.dumps({"lessons":[{"title":"概念说明","stage":"基础","minutes":5,"concepts":["a","b"],
                    "objective":"区分概念","hook":"有何区别","activity":"说明定义","checkpoint":"解释关系","exit_ticket":"反思"}]})
            else:
                relations=[] if len(calls)==1 else cycle[:1] if "修复员" in instruction and repair_succeeds else cycle
                yield json.dumps({"concepts":concepts,"relations":relations})
        result=run_workflow("material",model=model,course="测试课程",document_id=1,
                           sources=[{"id":1,"section":"结构","text":"概念甲由概念乙组成，二者需区分。"}],learner_evidence={})
        assert ("material" in result["data"]) is repair_succeeds
        assert sum("修复员" in c for c in calls)==1
