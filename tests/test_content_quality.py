from app import main
from app.guided import code_operation, learning_blocks, valid_checkpoint_prompt


def blocks(chunks):
    return learning_blocks([{'id': 1, 'name': 'tutorial.docx', 'chunks': chunks}], [],
                           main.is_heading_fragment, {'nodes': []}, debug_unlock=True)


def test_advice_and_summary_sections_do_not_gate_learning():
    result = blocks([
        {'section': '7.6 项目二小结', 'snippet': '图像分类项目的大部分代码是通用的。带着信心挑战下一项目。'},
        {'section': '9.3 进阶方向', 'snippet': '可以继续深入模型结构或小数据任务。'},
        {'section': '7.5 完整代码汇总', 'snippet': 'import torch'},
        {'section': '损失函数', 'snippet': '损失函数用于衡量预测值与目标值之间的差异。'},
    ])
    assert [block['title'] for block in result] == ['损失函数']


def test_import_alone_and_broken_code_cannot_support_questions():
    assert blocks([{'section': '示例', 'snippet': 'import torch'}]) == []
    assert blocks([{'section': '示例', 'snippet': 'output = model('}]) == []


def test_docx_code_question_recovers_full_section_and_names_operation():
    result = blocks([
        {'section': '求和示例', 'snippet': 'import math'},
        {'section': '求和示例', 'snippet': 'values = [1, 2, 3]'},
        {'section': '求和示例', 'snippet': 'total = sum(values)'},
        {'section': '求和示例', 'snippet': 'print(total)'},
    ])
    block, = result
    question, = block['questions']
    assert 'import math\nvalues = [1, 2, 3]\ntotal = sum(values)\nprint(total)' == question['evidence']['snippet']
    assert 'total = sum(values)' in question['prompt']
    assert '解释一行代码' not in question['prompt']


def test_model_question_gate_rejects_vague_code_and_advice():
    assert not valid_checkpoint_prompt('请分析 torch 如何改变参数并影响最终输出。', 'import torch')
    assert not valid_checkpoint_prompt('解释一行代码的作用并预测参数变化的影响。', 'import torch')
    assert not valid_checkpoint_prompt('判断你更缺模型结构理解还是小数据上出效果。', '后续学习建议')
    assert valid_checkpoint_prompt('解释 total = sum(values) 的输入与结果。', 'total = sum(values)')


def test_long_code_is_not_cut_at_retrieval_chunk_boundary():
    code = 'values = [1, 2, 3]\n' + '# 保留全部代码及其上下文\n' * 100 + 'total = sum(values)\nprint(total)'
    chunks = main.index_chunks('example.md', ('# 求和示例\n' + code).encode())
    # The parser must keep enough context for the operation detector even when
    # the index has split the source into retrieval chunks.
    combined = '\n'.join(part['snippet'] for part in chunks)
    assert code_operation({'section': '求和示例', 'snippet': combined}) == 'total = sum(values)'
