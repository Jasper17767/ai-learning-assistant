import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {graphData, layoutGraph, dependencyPath, cognitiveState, qualityMessages, relationOrigin, KnowledgeGraph} from '../static/knowledge-graph.js';
import {GuidedWorkspace} from '../static/guided-workspace.js';

const require = createRequire(import.meta.url);
const {compile} = require('@vue/compiler-dom');
const nodes = ['base', 'next', 'last', 'sibling', 'overview'].map(id => ({id, label: id}));
const edges = [
  {from: 'base', to: 'next', type: 'prerequisite'},
  {from: 'next', to: 'last', type: 'prerequisite'},
  {from: 'base', to: 'sibling', type: 'prerequisite'},
  {from: 'last', to: 'overview', type: 'part_of'},
];

function instance(values = {}) {
  const context = {...KnowledgeGraph.data(), material: {knowledge: {nodes, edges}}, profile: null, documents: [], ...values};
  for (const [name, getter] of Object.entries(KnowledgeGraph.computed)) Object.defineProperty(context, name, {get: () => getter.call(context)});
  for (const [name, method] of Object.entries(KnowledgeGraph.methods)) context[name] = method.bind(context);
  return context;
}

test('graph template compiles and contains no unescaped HTML injection', () => {
  assert.doesNotThrow(() => new Function(compile(KnowledgeGraph.template).code));
  assert.doesNotMatch(KnowledgeGraph.template, /v-html/);
});

test('material and cognition join by canonical concept id without mutating source data', () => {
  const material = {knowledge: {nodes, edges}};
  const snapshot = JSON.stringify(material);
  const profile = {nodes: [{id: 7, concept_id: 'base', type: 'topic', label: 'old name', mastery: 88, cognitive_state: 'developing'}]};
  const graph = graphData(material, profile);
  assert.equal(graph.nodes[0].id, 'base');
  assert.equal(graph.nodes[0].label, 'base');
  assert.equal(graph.nodes[0].mastery, 88);
  assert.equal(graph.nodes[1].mastery, null);
  assert.equal(JSON.stringify(material), snapshot);
});

test('empty failed material cannot be replaced by a stale student graph', () => {
  assert.equal(graphData({knowledge: {nodes: [], edges: []}}, {nodes: [{id: 'stale', type: 'topic'}]}).nodes.length, 0);
});

test('legacy profile fallback maps ids and removes star lines and invalid edges', () => {
  const graph = graphData(null, {nodes: [{id: 1, concept_id: 'base', type: 'topic'}, {id: 2, concept_id: 'next', type: 'topic'}],
    edges: [{from: 0, to: 1, type: 'practice'}, {from: 1, to: 2, type: 'prerequisite'},
      {from: 1, to: 2, type: 'prerequisite'}, {from: 1, to: 99, type: 'related'}, {from: 1, to: 1, type: 'related'}]});
  assert.equal(graph.edges.length, 1);
  assert.equal(graph.edges[0].from, 'base');
  assert.equal(graph.edges[0].to, 'next');
});

test('layout respects dependency order, separates independent nodes, and does not mutate input', () => {
  const snapshot = JSON.stringify(nodes);
  const layout = layoutGraph(nodes, edges);
  const positions = new Map(layout.nodes.map(node => [node.id, node]));
  for (const edge of edges.filter(edge => edge.type === 'prerequisite')) assert.ok(positions.get(edge.from).x < positions.get(edge.to).x);
  assert.ok(positions.get('overview').y > positions.get('last').y + 92);
  assert.equal(new Set(layout.nodes.map(node => node.x + ':' + node.y)).size, nodes.length);
  assert.equal(layout.cycle, false);
  assert.equal(JSON.stringify(nodes), snapshot);
});

test('empty graph and cyclic legacy graph have finite dimensions and a visible cycle signal', () => {
  assert.equal(layoutGraph([], []).cycle, false);
  const cyclic = layoutGraph(nodes, [...edges, {from: 'last', to: 'base', type: 'prerequisite'}]);
  assert.equal(cyclic.cycle, true);
  assert.ok(Number.isFinite(cyclic.width) && cyclic.width < 5000);
  assert.equal(cyclic.nodes.length, nodes.length);
});

test('focused dependency path excludes unrelated siblings and composition edges', () => {
  assert.deepEqual([...dependencyPath('next', edges)].sort(), ['base', 'last', 'next']);
  assert.deepEqual([...dependencyPath('overview', edges)], ['overview']);
});

test('course and learner views share node geometry and preserve selected concept', () => {
  const context = instance({selectedId: 'next'});
  const before = context.drawing.nodes.map(node => [node.id, node.x, node.y]);
  context.view = 'learner';
  assert.equal(context.active.id, 'next');
  assert.deepEqual(context.drawing.nodes.map(node => [node.id, node.x, node.y]), before);
  assert.ok(context.drawing.edges.every(edge => edge.type === 'prerequisite'));
  context.relationTypes.push('part_of');
  assert.equal(context.drawing.edges.length, 4);
});

test('search matches aliases case-insensitively and state filter never infers mastery from score', () => {
  const context = instance({material: {knowledge: {nodes: [{id: 'base', label: '反向传播', aliases: ['BackProp']}], edges: []}},
    profile: {nodes: [{id: 'base', type: 'topic', mastery: 88, cognitive_state: 'developing', evidence_strength: 'limited'}]}});
  context.query = 'BACKPROP';
  assert.equal(context.matches.length, 1);
  assert.equal(cognitiveState(context.matches[0]), 'developing');
  context.stateFilter = 'mastered';
  assert.equal(context.matches.length, 0);
  assert.equal(cognitiveState({mastery: null, cognitive_state: 'mastered'}), 'unassessed');
});

test('empty-graph failure, pending and missing materials remain actionable', () => {
  const messages = qualityMessages({knowledge: {nodes: [], quality: {status: 'needs_review', unresolved_issues: [{type: 'generation_failed'}]}}});
  assert.ok(messages.some(message => message.severe && /生成失败/.test(message.text)));
  assert.ok(qualityMessages(null, [{name: 'lesson.docx', graph_status: 'failed'}]).some(message => message.severe));
  assert.match(qualityMessages({knowledge: {quality: {status: 'needs_material', gaps: [{required_by: '反向传播', concept: '梯度'}]}}})[1].text, /梯度/);
  assert.match(qualityMessages(null, [{graph_status: 'unavailable'}])[0].text, /API Key/);
});

test('rule-inferred relations are labelled without claiming expert verification', () => {
  assert.match(relationOrigin({reason: '课程本体：基础'}), /规则推断/);
  assert.match(relationOrigin({sources: [{document_id: 1, chunk: 1}]}), /需结合原文审阅/);
});

test('mixed graph version warning identifies historical sources without marking a new graph as old', () => {
  const material = {knowledge: {quality: {version: 7, status: 'mixed_versions', documents: [
    {document_id: 1, name: '原有教程.md', version: 6, status: 'validated'},
    {document_id: 2, name: '新联网课程', version: 7, status: 'validated'},
  ]}}};
  const messages = qualityMessages(material);
  assert.equal(messages.length, 1);
  assert.match(messages[0].text, /课程合并图谱/);
  assert.match(messages[0].text, /《原有教程.md》（规则 v6）/);
  assert.match(messages[0].text, /不表示新图谱生成失败/);
  assert.doesNotMatch(messages[0].text, /这是旧版图谱/);
  material.knowledge.quality.status = 'legacy';
  assert.match(qualityMessages(material)[0].text, /课程合并图谱/);
});

test('current-only graphs have no legacy warning and missing versions are explicitly uncertain', () => {
  assert.deepEqual(qualityMessages({knowledge: {quality: {version: 7, status: 'validated',
    documents: [{document_id: 2, name: '新联网课程', version: 7, status: 'validated'}]}}}), []);
  const messages = qualityMessages({knowledge: {quality: {version: 7, status: 'legacy',
    documents: [{document_id: 1}]}}}, [{id: 1, name: '缺少版本的资料'}]);
  assert.match(messages[0].text, /《缺少版本的资料》（未记录校验版本）/);
  assert.match(messages[0].text, /尚未按当前规则 v7 复核/);
});

test('source buttons resolve existing citations and do not invent missing text', () => {
  const context = instance({material: {sources: [{document_id: 2, chunk: 3, snippet: 'actual source'}]}});
  assert.equal(context.refs([{document_id: 2, chunk: 3}])[0].snippet, 'actual source');
  assert.equal(context.refs([{document_id: 2, chunk: 99}]).length, 0);
});

test('entering a learning task preserves locks and does not call the model or activate locked sections', async () => {
  const context = {focusConcept: 'base', state: {sections: [{id: 'unit', title: '目标小节', concept_ids: ['base'], status: 'locked'}]},
    activate() { assert.fail('A locked section must not be activated'); }};
  await GuidedWorkspace.methods.openConcept.call(context);
  assert.match(context.notice, /先修/);
});

test('learning task navigation uses an existing unlocked section and explains absent matches', async () => {
  let activated;
  const context = {focusConcept: 'base', state: {sections: [{id: 'unit', title: '目标小节', concept_ids: ['base'], status: 'current'}]},
    async activate(section) { activated = section.id; }};
  await GuidedWorkspace.methods.openConcept.call(context);
  assert.equal(activated, 'unit');
  context.focusConcept = 'absent';
  await GuidedWorkspace.methods.openConcept.call(context);
  assert.match(context.notice, /没有对应知识点/);
});
