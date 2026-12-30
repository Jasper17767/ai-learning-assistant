"""Literal evidence selection and actionable repairs, independent of subject matter."""
import json

import pytest

from app import online_learning as online, project_path as path
from test_project_path import sample, INTAKE


def selected_node(node, fragments):
    payload = node.model_dump(exclude={'quote'})
    payload['quote_id'] = next(f['id'] for f in fragments if f['source'] == node.sources[0])
    return payload


def test_fragment_spans_are_bounded_and_never_combine_sources():
    sources = [dict(id=1, text='The definition begins here ' + 'ordinary text ' * 60),
               dict(id=2, text='and ends in a different source. ' * 20),
               dict(id=3, text='字' * 257)]
    fragments = path.quote_fragments(sources)
    assert len({f['id'] for f in fragments}) == len(fragments)
    for fragment in fragments:
        assert 8 <= len(fragment['text']) <= 250
        assert fragment['text'] in sources[fragment['source'] - 1]['text']
    assert sum(len(f['text']) for f in fragments if f['source'] == 3) == 257


def test_all_invalid_quotes_are_reported_with_ids_and_citations():
    graph, plan, sources = sample(False)
    graph.concepts[0].quote = 'This sentence starts here and continues elsewhere.'
    sources[0]['text'] = 'This sentence starts here'
    sources[1]['text'] = ' and continues elsewhere.'
    graph.concepts[0].sources = [1, 2]
    graph.concepts[1].quote = 'A paraphrase instead of a literal sentence.'
    with pytest.raises(path.QuoteValidationError) as caught:
        path.assemble(graph, plan, sources, 1)
    assert {issue['id'] for issue in caught.value.issues} == {'0', '1'}
    assert caught.value.issues[0]['sources'] == [1, 2]
    assert 'id=0' in str(caught.value) and 'id=1' in str(caught.value)


def test_generation_selects_exact_span_and_retries_wrong_source(monkeypatch):
    graph, plan, sources = sample(False)
    calls = []
    fragments = path.quote_fragments(sources)
    def completion(prompt, context, **options):
        calls.append(context)
        payload = graph.model_dump()
        payload['concepts'] = [selected_node(n, fragments) for n in graph.concepts]
        if len(calls) == 1:
            payload['concepts'][0]['quote_id'] = fragments[1]['id']
        yield json.dumps(payload)
    monkeypatch.setattr(online, 'completion', completion)
    result = path.propose('整理文本并核对结果', plan, sources, [], INTAKE, None)
    assert len(calls) == 2
    assert 'quote_id' in calls[1]['format_errors'][0]
    assert 'text' not in calls[0]['source_catalog'][0]
    assert result == graph
    path.assemble(result, plan, sources, 1)


def test_empty_patch_retries_with_all_issues_then_repairs_literal_quotes(monkeypatch):
    graph, plan, sources = sample(False)
    graph.concepts[0].quote = 'This is a paraphrased definition.'
    graph.concepts[2].quote = 'This is a different paraphrased definition.'
    original = graph.model_copy(deep=True)
    fragments = path.quote_fragments(sources)
    calls = []
    def completion(prompt, context, **options):
        calls.append(context)
        updates = [] if len(calls) == 1 else [selected_node(graph.concepts[i], fragments) for i in [0, 2]]
        yield json.dumps({'update_concepts': updates})
    monkeypatch.setattr(online, 'completion', completion)
    result = path.propose('整理文本并核对结果', plan, sources, ['缺少可核验依据'], INTAKE, graph)
    assert len(calls) == 2 and graph == original
    assert {issue['id'] for issue in calls[0]['quote_issues']} == {'0', '2'}
    assert 'id=0' in calls[1]['format_errors'][0] and 'id=2' in calls[1]['format_errors'][0]
    assert result.concepts[1] == original.concepts[1]
    assert result.relations == original.relations
    assert not path.quote_issues(result, sources)
    path.assemble(result, plan, sources, 1)


def test_permanent_empty_patch_keeps_each_attempt_and_stops(monkeypatch):
    graph, plan, sources = sample(False)
    calls = []
    def completion(prompt, context, **options):
        calls.append(context)
        yield '{}'
    monkeypatch.setattr(online, 'completion', completion)
    with pytest.raises(path.GraphRepairError) as caught:
        path.propose('整理文本并核对结果', plan, sources, ['修正定义'], INTAKE, graph)
    assert len(calls) == len(caught.value.patch_attempts) == 3
    assert all('未改变' in a['validation_error'] for a in caught.value.patch_attempts)
    assert '未改变' in calls[1]['format_errors'][0]
