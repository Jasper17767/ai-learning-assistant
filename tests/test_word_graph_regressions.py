from io import BytesIO
import json
from docx import Document
import pytest
from app.main import index_chunks
from app.course_material import Knowledge, select_sources, source_batches, build_knowledge
from app.knowledge_quality import refine_knowledge, grounded_definition, vocabulary_key
from app.guided import front_matter, order_learning_blocks
from app.agents import run_workflow


def test_one_hundred_word_paragraphs_keep_middle_definitions_and_original_ids():
    doc=Document();doc.add_heading('3.3 训练原理',2)
    for i in range(120):doc.add_paragraph(f'概念{i}：表示训练中的第{i}种可解释的独立知识。')
    data=BytesIO();doc.save(data)
    chunks=index_chunks('notes.docx',data.getvalue());sources=select_sources(chunks)
    assert len(sources)==120
    assert all(any(f'概念{i}：' in s['text'] for s in sources) for i in range(120))
    assert all(s['text']==chunks[s['id']-1]['snippet'] for s in sources)
    batches=source_batches(sources,budget=1000)
    assert len(batches)>1 and [s['id'] for b in batches for s in b]==[s['id'] for s in sources]


@pytest.mark.parametrize('definition',[
    '反向传播：沿计算图运用链式法则求梯度。','计算图：记录运算依赖。',
    '池化层：在局部区域聚合数值。','梯度下降（gradient descent）：根据梯度更新参数。'])
def test_colon_and_ordinary_predicate_definitions_are_recoverable(definition):
    label=definition.split('：')[0].split('（')[0]
    assert grounded_definition(definition,[label])==definition
    assert grounded_definition('后续需要学习'+definition,[label]) is None


def test_missing_computation_graph_is_visible_and_sgd_cannot_alias_general_optimizer():
    nodes=[{'id':str(i),'label':label,'summary':label,'sources':[1],
            'aliases':['SGD'] if label=='优化器' else []} for i,label in enumerate(['反向传播','损失函数','梯度','优化器','SGD'])]
    refined,quality=refine_knowledge(Knowledge(concepts=nodes),[{'id':1,'text':'损失函数是目标。梯度表示局部变化率。反向传播计算梯度。'}])
    assert quality['status']=='needs_material' and any(g['concept']=='计算图' for g in quality['gaps'])
    assert 'SGD' not in next(n.aliases for n in refined.concepts if n.label=='优化器')
    assert vocabulary_key('泛化')==vocabulary_key('泛化能力')


def test_known_generic_alias_and_contradictory_unknown_composition_do_not_pass_silently():
    nodes=[{'id':c,'label':label,'summary':label,'sources':[1]} for c,label in [('a','过拟合'),('b','泛化'),('c','某种部件'),('d','某个整体')]]
    raw=Knowledge(concepts=nodes,relations=[{'source':'a','target':'b','type':'prerequisite','reason':'先理解过拟合才能理解泛化','sources':[1]},
        {'source':'c','target':'d','type':'contains','reason':'某种部件是某个整体的一部分','sources':[1]}])
    refined,q=refine_knowledge(raw,[{'id':1,'text':'过拟合指训练适应过度。泛化表示未见数据的表现。某个整体包含某种部件。'}])
    assert not any(e.type=='prerequisite' for e in refined.relations)
    assert q['status']=='needs_review' and q['unresolved_issues']


def test_numbered_goals_and_references_are_not_scored_reading_units():
    assert front_matter('1.2 完成本项目后，你应该能够')
    assert front_matter('六、参考资料（延伸阅读）')
    assert not front_matter('3.3 损失、梯度与反向传播')


def test_reading_order_cannot_override_prerequisites_with_document_positions():
    blocks=[{'id':'later','concept_ids':['b']},{'id':'first','concept_ids':['a']}]
    order=order_learning_blocks(blocks,{'later':0,'first':1},[{'from':'a','to':'b','type':'prerequisite'}])
    assert [b['id'] for b in order]==['first','later']


def test_more_than_six_dialogue_targets_are_batched_and_each_has_a_status():
    calls=[]
    def model(instruction,context,**kwargs):
        calls.append(context)
        yield json.dumps({'observations':[]})
    candidates=[{'id':str(i),'label':f'概念{i}','summary':'定义','refs':[]} for i in range(13)]
    result=run_workflow('assessment',model=model,answer='我认为'+ '；'.join(f'概念{i}表示一种对象' for i in range(13)),candidates=candidates)
    assert len(calls)==16  # Three first passes, then one independent review per target.
    assert {r['concept_id'] for r in result['data']['target_assessments']}=={c['id'] for c in candidates}
    assert result['data']['observations']==[]


def test_interleaved_section_dependencies_split_without_losing_reading_context():
    blocks=[{'id':'one','concept_ids':['a','c']},{'id':'two','concept_ids':['b','d']}]
    edges=[{'from':a,'to':b,'type':'prerequisite'} for a,b in [('a','b'),('b','c'),('c','d')]]
    seeds={'one':[(1,3)],'two':[(1,7)]}
    result=order_learning_blocks(blocks,{'one':0,'two':1},edges,seeds)
    assert [b['concept_ids'][0] for b in result]==['a','b','c','d']
    assert all(seeds[b['id']] for b in result)
    assert all(b['split_reason'] for b in result)


def test_combined_topics_and_layout_artifacts_do_not_duplicate_atomic_concepts():
    raw=Knowledge(concepts=[{'id':str(i),'label':label,'summary':label,'sources':[1]} for i,label in enumerate([
        '反向传播','数据集划分','计算图与自动微分','本项目CNN结构与形状表','求梯度与参数更新'])])
    result,quality=refine_knowledge(raw,[{'id':1,'text':'数据划分：分隔训练集和测试集。计算图：记录运算依赖。损失函数是优化目标。梯度表示局部变化。反向传播计算梯度。'}])
    labels=[c.label for c in result.concepts]
    assert labels.count('数据划分')==1 and labels.count('计算图')==1
    assert not any('形状表' in label or '与' in label for label in labels)
    assert grounded_definition('CNN包含池化层。关键区分：求梯度与用梯度更新参数。',['池化层','梯度']) is None


def test_empty_first_assessment_cannot_hide_a_misconception_from_target_review():
    calls=[];answer='我认为SGD应该沿梯度同方向更新参数。'
    def model(instruction,context,**kwargs):
        calls.append(context)
        yield json.dumps({'observations':[] if len(calls)==1 else [{'candidate':1,'score':10,
            'quote':answer,'feedback':'应沿负梯度方向。','next_step':'核对更新公式。','evidence_kind':'misconception'}]})
    result=run_workflow('assessment',model=model,answer=answer,candidates=[{'id':'sgd','label':'SGD','summary':'沿负梯度更新','refs':[]}])
    assert result['data']['observations'][0]['score']==10 and len(calls)==2
    assert len(calls[-1]['candidates'])==1 and 'context' not in calls[-1]


def test_batches_recover_cross_batch_dependencies_and_keep_every_source(monkeypatch):
    from app import agents
    sources=[{'id':1,'text':'张量是数值的多维表示。','section':'张量'},
             {'id':2,'text':'前向传播是从输入到输出的计算。','section':'前向传播'}]
    monkeypatch.setattr(agents,'source_batches',lambda value:[[value[0]],[value[1]]])
    def model(instruction,context,**kwargs):
        s=context['sources'][0];label='张量' if s['id']==1 else '前向传播'
        yield json.dumps({'concepts':[{'id':'c','label':label,'summary':s['text'],'sources':[s['id']]}]})
    result=agents.extract_knowledge({'model':model,'trace':[],'data':{'course':'原理','document_id':1,'sources':sources}})['data']
    labels={c['id']:c['label'] for c in result['concepts'].values()}
    assert any((labels[e['from']],labels[e['to']])==('张量','前向传播') for e in result['knowledge_edges'])
    assert result['knowledge_quality']['processing']['processed_source_ids']==[1,2]


def test_repeated_mentions_cannot_create_an_unconstrained_earlier_checkpoint():
    blocks=[{'id':'owner-b','concept_ids':['b']},{'id':'mention-b','concept_ids':['b']},{'id':'a','concept_ids':['a']}]
    result=order_learning_blocks(blocks,{'owner-b':2,'mention-b':0,'a':1},[{'from':'a','to':'b','type':'prerequisite'}])
    positions={c:i for i,b in enumerate(result) for c in b['concept_ids']}
    assert positions['a'] < positions['b']
    assert sum('b' in b['concept_ids'] for b in result)==1


def test_retrieving_dropout_does_not_score_it_for_an_sgd_only_statement():
    answer='我认为SGD应该沿梯度同方向更新。'
    def model(*args,**kwargs):
        yield json.dumps({'observations':[{'candidate':1,'score':10,'quote':answer,
            'feedback':'更新符号错误。','next_step':'检查公式。','evidence_kind':'misconception'}]})
    result=run_workflow('assessment',model=model,answer=answer,
        candidates=[{'id':'d','label':'Dropout','summary':'随机屏蔽表示','refs':[]}])
    assert result['data']['observations']==[]
    assert result['data']['target_assessments']==[{'concept_id':'d','status':'insufficient_evidence'}]


def test_pure_help_does_not_become_evidence_even_if_provider_would_invent_scores():
    def model(*args,**kwargs):
        raise AssertionError('Pure help must not be sent for scoring')
        yield ''
    result=run_workflow('assessment',model=model,answer='我还不理解反向传播和损失函数的关系，请给我提示好吗？',
        candidates=[{'id':'b','label':'反向传播','summary':'求梯度','refs':[]}])
    assert result['data']['observations']==[] and result['data']['assessment_status']=='no_evidence'


def test_failed_generation_never_reports_an_empty_graph_as_validated():
    from app.course_material import course_material
    result=course_material([{'id':5,'material':{'status':'failed'}}])
    assert result['knowledge']['quality']['status']=='needs_review'
    assert result['knowledge']['quality']['unresolved_issues'][0]['type']=='generation_failed'
    assert result['plan']=={'nodes':[],'edges':[]}
