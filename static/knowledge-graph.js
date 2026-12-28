export const RELATIONS = {
  prerequisite: {label: '先修', color: '#64748B', dash: '', description: '基础知识 → 后续知识'},
  part_of: {label: '组成', color: '#7C3AED', dash: '7 4', description: '组成部分 → 整体，不代表先学'},
  is_a: {label: '特化', color: '#C2410C', dash: '3 4', description: '具体形式 → 一般概念，不代表先学'},
  related: {label: '相关', color: '#0891B2', dash: '2 5', description: '教学关联，无先修方向'},
};
export const STATES = {unassessed: '待评估', developing: '学习中', mastered: '已掌握', needs_review: '需复习'};
export const STRENGTHS = {none: '暂无证据', limited: '证据有限', supported: '多次应用支持', conflicted: '证据冲突'};

export function graphData(material, profile) {
  const topics = (profile?.nodes || []).filter(node => node.type === 'topic');
  const byConcept = new Map(topics.map(node => [node.concept_id || node.id, node]));
  const knowledge = material?.knowledge || {};
  const authoritative = Array.isArray(knowledge.nodes);
  const concepts = authoritative ? knowledge.nodes : topics.map(node => ({...node, id: node.concept_id || node.id}));
  const nodes = concepts.map(node => ({...node, assessment: null, mastery: null, evidence_count: 0,
    ...byConcept.get(node.id), id: node.id, label: node.label,
    kind: node.kind || node.concept_kind || 'concept', sources: node.sources || []}));
  const ids = new Set(nodes.map(node => node.id));
  const topicIds = new Map(topics.map(node => [node.id, node.concept_id || node.id]));
  const seen = new Set();
  const edges = (authoritative ? knowledge.edges || [] : profile?.edges || []).flatMap(edge => {
    const source = ids.has(edge.from) ? edge.from : topicIds.get(edge.from);
    const target = ids.has(edge.to) ? edge.to : topicIds.get(edge.to);
    const key = JSON.stringify([source, target, edge.type]);
    if (!RELATIONS[edge.type] || !ids.has(source) || !ids.has(target) || source === target || seen.has(key)) return [];
    seen.add(key);
    return [{...edge, from: source, to: target, key}];
  });
  return {nodes, edges};
}

export function cognitiveState(node) {
  if (node.mastery == null) return 'unassessed';
  return Object.hasOwn(STATES, node.cognitive_state) ? node.cognitive_state : 'unassessed';
}

export function dependencyPath(id, edges) {
  const collect = direction => {
    const visited = new Set([id]), pending = [id];
    while (pending.length) {
      const current = pending.pop();
      for (const edge of edges) {
        if (edge.type !== 'prerequisite' || edge[direction === 'up' ? 'to' : 'from'] !== current) continue;
        const next = edge[direction === 'up' ? 'from' : 'to'];
        if (!visited.has(next)) { visited.add(next); pending.push(next); }
      }
    }
    return visited;
  };
  return new Set([...collect('up'), ...collect('down')]);
}

export function layoutGraph(nodes, edges) {
  const ids = new Set(nodes.map(node => node.id));
  const dependencies = edges.filter(edge => edge.type === 'prerequisite' && ids.has(edge.from) && ids.has(edge.to));
  const parents = new Map(nodes.map(node => [node.id, new Set()]));
  const children = new Map(nodes.map(node => [node.id, new Set()]));
  for (const edge of dependencies) { parents.get(edge.to).add(edge.from); children.get(edge.from).add(edge.to); }
  const pending = nodes.filter(node => !parents.get(node.id).size).map(node => node.id);
  const remaining = new Map(nodes.map(node => [node.id, parents.get(node.id).size]));
  const levels = new Map(nodes.map(node => [node.id, 0]));
  const visited = new Set();
  while (pending.length) {
    const id = pending.shift(); visited.add(id);
    for (const child of children.get(id)) {
      levels.set(child, Math.max(levels.get(child), levels.get(id) + 1));
      remaining.set(child, remaining.get(child) - 1);
      if (remaining.get(child) === 0) pending.push(child);
    }
  }
  const independent = nodes.filter(node => !parents.get(node.id).size && !children.get(node.id).size);
  const isolated = new Set(independent.map(node => node.id));
  const layers = [];
  for (const node of nodes.filter(node => !isolated.has(node.id))) {
    const level = visited.has(node.id) ? levels.get(node.id) : 0;
    (layers[level] ||= []).push(node);
  }
  const rank = new Map();
  for (const layer of layers) (layer || []).forEach((node, index) => rank.set(node.id, index));
  for (let sweep = 0; sweep < 4; sweep++) {
    const forward = sweep % 2 === 0;
    const ordered = forward ? [...layers] : [...layers].reverse();
    for (const layer of ordered) {
      if (!layer) continue;
      const barycenter = node => {
        const neighbors = [...(forward ? parents : children).get(node.id)];
        return neighbors.length ? neighbors.reduce((total, id) => total + (rank.get(id) || 0), 0) / neighbors.length : rank.get(node.id);
      };
      layer.sort((left, right) => barycenter(left) - barycenter(right));
      layer.forEach((node, index) => rank.set(node.id, index));
    }
  }
  const placed = layers.flatMap((layer, level) => (layer || []).map((node, index) => ({...node, x: 28 + level * 256, y: 44 + index * 112})));
  const dependencyBottom = Math.max(20, ...placed.map(node => node.y + 92));
  const independentTop = placed.length ? dependencyBottom + 64 : 48;
  const columns = Math.max(1, Math.min(4, layers.length || 3));
  independent.forEach((node, index) => placed.push({...node, x: 28 + index % columns * 256, y: independentTop + Math.floor(index / columns) * 112}));
  const byId = new Map(placed.map(node => [node.id, node]));
  return {nodes: placed, edges: edges.filter(edge => byId.has(edge.from) && byId.has(edge.to)).map(edge => ({...edge, a: byId.get(edge.from), b: byId.get(edge.to)})),
    width: Math.max(320, ...placed.map(node => node.x + 240)), height: Math.max(200, ...placed.map(node => node.y + 120)),
    independentTop, hasIndependent: independent.length > 0, hasDependencies: dependencies.length > 0,
    cycle: visited.size !== nodes.length};
}

export function relationOrigin(edge) {
  if (/课程本体|教学关联/.test(edge?.reason || '')) return '课程规则推断（非原文逐字关系）';
  return '未标注推断类型，需结合原文审阅';
}

export function qualityMessages(material, documents = []) {
  const quality = material?.knowledge?.quality || {};
  const messages = [];
  const add = (text, severe = false) => messages.push({text, severe});
  if (quality.status === 'needs_review') add('图谱待审阅：部分关系或教案存在冲突；学习卡片可能已暂停发布。', true);
  if (quality.status === 'needs_material') add('基础资料不完整，请补充缺失概念后重新构建。');
  const reports = quality.documents || [];
  if (quality.status === 'provisional') add('已发布待核验图谱。请在项目资料中查看未解决的问题。', true);
  const legacy = quality.version ? reports.filter(report => (report.version || 0) < quality.version) : [];
  const current = reports.filter(report => !legacy.includes(report));
  if (legacy.length) {
    const names = legacy.map(report => {
      const name = report.name || documents.find(document => document.id === report.document_id)?.name || '资料 #' + report.document_id;
      return '《' + name + '》（' + (report.version ? '规则 v' + report.version : '未记录校验版本') + '）';
    }).join('、');
    add((current.length ? '当前显示的是课程合并图谱：包含 ' + current.length + ' 份使用当前或更新规则的资料，以及 ' + legacy.length + ' 份历史规则资料。' :
      '当前显示的 ' + legacy.length + ' 份资料尚未按当前规则 v' + quality.version + ' 复核。') +
      '需复核的资料：' + names + '。版本提示仅针对这些历史资料，不表示新图谱生成失败。');
  } else if (quality.status === 'legacy' || quality.status === 'mixed_versions') {
    add('部分图谱缺少当前校验规则的记录，请在资料与图谱中核对各份资料；这不表示新图谱生成失败。');
  }
  for (const issue of quality.unresolved_issues || []) {
    const label = issue.type === 'generation_failed' ? '图谱生成失败，请在课程资料中查看错误并重试。' :
      '待审阅：' + [issue.type, issue.concept || issue.from || issue.alias, issue.to].filter(Boolean).join(' · ');
    add(label, issue.type === 'generation_failed');
  }
  for (const gap of quality.gaps || []) add('基础缺口：' + gap.required_by + ' 需要 ' + gap.concept + '。' + (gap.action || ''));
  for (const doc of documents) {
    const status = doc.graph_status || doc.material?.status;
    if (status === 'failed') add((doc.name || '课程资料') + '：生成失败，请打开课程资料重试。', true);
    if (status === 'unavailable') add((doc.name || '课程资料') + '：尚未配置可用模型，请先检查模型与 API Key。');
    if (['pending', 'generating'].includes(status)) add((doc.name || '课程资料') + '：' + (status === 'generating' ? '正在构建，请稍候刷新。' : '等待生成图谱。'));
  }
  return messages.filter((message, index) => messages.findIndex(other => other.text === message.text) === index);
}

export const KnowledgeGraph = {
  props: {material: Object, profile: Object, documents: {type: Array, default: () => []}, loading: Boolean, error: String},
  emits: ['sources', 'documents', 'learn', 'refresh'],
  data: () => ({view: 'course', selectedId: '', selectedEdge: '', query: '', stateFilter: '', focusPath: false,
    relationTypes: ['prerequisite'], scale: 1, expanded: false}),
  computed: {
    relations() { return RELATIONS; },
    states() { return STATES; },
    strengths() { return STRENGTHS; },
    dataGraph() { return graphData(this.material, this.profile); },
    active() { return this.dataGraph.nodes.find(node => node.id === this.selectedId) || this.dataGraph.nodes[0]; },
    pathIds() { return dependencyPath(this.active?.id, this.dataGraph.edges); },
    matches() {
      const query = this.query.trim().toLocaleLowerCase();
      return this.dataGraph.nodes.filter(node => (!query || [node.label, ...(node.aliases || [])].some(label => label.toLocaleLowerCase().includes(query))) &&
        (!this.stateFilter || node.kind !== 'overview' && cognitiveState(node) === this.stateFilter));
    },
    matchIds() { return new Set(this.matches.map(node => node.id)); },
    drawing() {
      const nodes = this.dataGraph.nodes.filter(node => !this.focusPath || this.pathIds.has(node.id));
      const graph = layoutGraph(nodes, this.dataGraph.edges);
      return {...graph, edges: graph.edges.filter(edge => this.relationTypes.includes(edge.type))};
    },
    edge() { return this.dataGraph.edges.find(edge => edge.key === this.selectedEdge); },
    messages() { return qualityMessages(this.material, this.documents); },
    links() { return this.dataGraph.edges.filter(edge => edge.from === this.active?.id || edge.to === this.active?.id); },
    counts() { return Object.fromEntries(Object.keys(RELATIONS).map(type => [type, this.dataGraph.edges.filter(edge => edge.type === type).length])); },
    stateCounts() { return Object.fromEntries(Object.keys(STATES).map(state => [state, this.dataGraph.nodes.filter(node => node.kind !== 'overview' && cognitiveState(node) === state).length])); },
    searchActive() { return Boolean(this.query.trim() || this.stateFilter); },
  },
  watch: {
    material() { this.ensureSelection(); this.$nextTick(this.fit); },
    focusPath() { this.$nextTick(this.fit); },
    expanded() { this.$nextTick(this.fit); },
    view() { this.stateFilter = ''; },
  },
  methods: {
    state: cognitiveState,
    origin: relationOrigin,
    ensureSelection() {
      if (this.dataGraph.nodes.some(node => node.id === this.selectedId)) return;
      const degree = id => this.dataGraph.edges.filter(edge => edge.type === 'prerequisite' && (edge.from === id || edge.to === id)).length;
      const candidates = this.dataGraph.nodes.filter(node => node.kind !== 'overview');
      const node = candidates.find(node => cognitiveState(node) === 'needs_review') ||
        [...candidates].sort((left, right) => degree(right.id) - degree(left.id))[0] || this.dataGraph.nodes[0];
      this.selectedId = node?.id || '';
    },
    choose(id, center = false) {
      this.selectedId = id; this.selectedEdge = '';
      if (center) this.$nextTick(() => this.center(id));
    },
    title(node) {
      return node.label + (this.view === 'learner' ? '；' + STATES[cognitiveState(node)] + '；' +
        (STRENGTHS[node.evidence_strength] || '证据待核对') + (node.readiness === 'blocked' ? '；先修待验证' : '') : node.kind === 'overview' ? '；总览节点' : '；知识概念');
    },
    labelLines(label) { const letters = Array.from(label); return [letters.slice(0, 14).join(''), letters.length > 14 ? letters.slice(14, 27).join('') + (letters.length > 27 ? '…' : '') : '']; },
    refs(items = []) {
      return items.flatMap(ref => {
        if (ref.snippet || ref.content) return [ref];
        return (this.material?.sources || []).filter(source => source.document_id === ref.document_id && source.chunk === ref.chunk);
      });
    },
    sources(items) { const refs = this.refs(items); if (refs.length) { this.expanded = false; this.$emit('sources', refs); } },
    relationLabel(edge) {
      const other = this.dataGraph.nodes.find(node => node.id === (edge.from === this.active?.id ? edge.to : edge.from));
      const label = edge.type === 'prerequisite' ? (edge.to === this.active?.id ? '先修' : '后续') : RELATIONS[edge.type].label;
      return label + ' · ' + (other?.label || '未知知识点');
    },
    edgeTitle(edge) {
      const labels = new Map(this.dataGraph.nodes.map(node => [node.id, node.label]));
      return labels.get(edge.from) + (edge.type === 'related' ? ' ↔ ' : ' → ') + labels.get(edge.to) + ' · ' + RELATIONS[edge.type].label;
    },
    edgePath(edge) {
      const {a: source, b: target} = edge;
      if (target.x > source.x) return 'M' + (source.x + 212) + ',' + (source.y + 46) + ' C' + (source.x + 240) + ',' + (source.y + 46) + ' ' + (target.x - 28) + ',' + (target.y + 46) + ' ' + target.x + ',' + (target.y + 46);
      if (target.x === source.x) return 'M' + (source.x + 212) + ',' + (source.y + 46) + ' C' + (source.x + 244) + ',' + (source.y + 46) + ' ' + (target.x + 244) + ',' + (target.y + 46) + ' ' + (target.x + 212) + ',' + (target.y + 46);
      return 'M' + source.x + ',' + (source.y + 46) + ' C' + (source.x - 24) + ',' + (source.y + 46) + ' ' + (target.x + 240) + ',' + (target.y + 46) + ' ' + (target.x + 212) + ',' + (target.y + 46);
    },
    edgeMuted(edge) { return this.searchActive ? !(this.matchIds.has(edge.from) || this.matchIds.has(edge.to)) : !this.pathIds.has(edge.from) || !this.pathIds.has(edge.to); },
    nodeMuted(node) { return this.searchActive ? !this.matchIds.has(node.id) : false; },
    fit(overview = false) {
      const viewport = this.$refs.viewport;
      if (!viewport) return;
      const nodes = this.drawing.nodes;
      const left = Math.min(0, ...nodes.map(node => node.x - 20));
      const top = this.focusPath ? Math.max(0, Math.min(...nodes.map(node => node.y)) - 24) : 0;
      const width = Math.max(320, ...nodes.map(node => node.x + 244)) - left;
      const height = Math.max(180, ...nodes.map(node => node.y + 120)) - top;
      const minimum = overview === true ? .15 : viewport.clientWidth < 600 ? .9 : .75;
      this.scale = Math.max(minimum, Math.min(1, (viewport.clientWidth - 24) / width, (viewport.clientHeight - 24) / height));
      this.$nextTick(() => { viewport.scrollLeft = left * this.scale; viewport.scrollTop = top * this.scale; });
      if (overview !== true && this.active) this.$nextTick(() => this.center(this.active.id));
    },
    zoom(factor) {
      const viewport = this.$refs.viewport;
      if (!viewport) return;
      const old = this.scale;
      const centerX = (viewport.scrollLeft + viewport.clientWidth / 2) / old;
      const centerY = (viewport.scrollTop + viewport.clientHeight / 2) / old;
      this.scale = Math.max(.15, Math.min(2.5, old * factor));
      this.$nextTick(() => { viewport.scrollLeft = centerX * this.scale - viewport.clientWidth / 2; viewport.scrollTop = centerY * this.scale - viewport.clientHeight / 2; });
    },
    center(id) {
      const element = [...(this.$refs.canvas?.querySelectorAll('[data-concept]') || [])].find(node => node.dataset.concept === id);
      const bounds = element?.getBoundingClientRect(), viewport = this.$refs.viewport?.getBoundingClientRect();
      if (bounds && viewport) this.$refs.viewport.scrollTo({left: this.$refs.viewport.scrollLeft + bounds.left + bounds.width / 2 - viewport.left - viewport.width / 2,
        top: this.$refs.viewport.scrollTop + bounds.top + bounds.height / 2 - viewport.top - viewport.height / 2});
    },
    wheel(event) { if (event.ctrlKey || event.metaKey) { event.preventDefault(); this.zoom(event.deltaY > 0 ? .9 : 1.1); } },
    panStart(event) {
      if (event.button !== 0 || event.target.closest('[role="button"]')) return;
      this.drag = {x: event.clientX, y: event.clientY, left: this.$refs.viewport.scrollLeft, top: this.$refs.viewport.scrollTop};
      this.$refs.viewport.setPointerCapture(event.pointerId);
    },
    panMove(event) { if (this.drag) { this.$refs.viewport.scrollLeft = this.drag.left - event.clientX + this.drag.x; this.$refs.viewport.scrollTop = this.drag.top - event.clientY + this.drag.y; } },
    panEnd() { this.drag = null; },
    date(timestamp) { return timestamp ? new Date(timestamp * 1000).toLocaleString('zh-CN', {hour12: false}) : '时间未记录'; },
    exclusion(entry) { return entry.accepted ? '已计入' : ({not_concept_evidence: '来源核对，不测概念', duplicate: '重复表达或同次事件', stale: '超过30天，待复核', outside_recent_window: '超出近期窗口', unscored: '尚未评分', future_timestamp: '时间异常'})[entry.exclusion_reason] || '暂未计入'; },
    escape(event) { if (event.key === 'Escape') this.expanded = false; },
    toggleExpanded() { this.expanded = !this.expanded; this.$nextTick(() => this.$refs.expandButton?.focus()); },
  },
  mounted() {
    this.ensureSelection();
    this.observer = new ResizeObserver(entries => {
      const width = entries[0].contentRect.width;
      if (width !== this.lastWidth) { this.lastWidth = width; this.fit(); }
    });
    this.observer.observe(this.$el);
    window.addEventListener('keydown', this.escape);
    window.addEventListener('resize', this.fit);
    this.$nextTick(this.fit);
  },
  beforeUnmount() { this.observer?.disconnect(); window.removeEventListener('keydown', this.escape); window.removeEventListener('resize', this.fit); },
  template: `
  <section class="knowledge-panel" :class="{'is-expanded':expanded}" aria-label="知识图谱探索器">
    <header class="kg-header">
      <div><h2>知识图谱与认知画像</h2><p>看清知识依赖，依据学习证据决定下一步。</p></div>
      <div class="kg-header-actions"><button :disabled="loading" @click="$emit('refresh')">{{loading ? '正在刷新…' : '刷新数据'}}</button><button @click="$emit('documents')">课程资料与重试</button></div>
    </header>
    <div v-if="error" class="kg-alert is-error" role="alert">{{error}}</div>
    <div v-if="messages.length" class="kg-alert" :class="{'is-error':messages.some(message=>message.severe)}" role="status"><p v-for="message in messages" :key="message.text">{{message.text}}</p><button @click="$emit('documents')">打开课程资料处理</button></div>
    <p class="kg-disclaimer">质量标记仅代表程序规则检查，不等同独立专家验收。组成、特化和相关关系不代表学习先修。</p>
    <details v-if="material?.knowledge?.quality?.corrections?.length" class="kg-audit"><summary>图谱校验与修正记录（{{material.knowledge.quality.corrections.length}}）</summary><p v-for="(item,index) in material.knowledge.quality.corrections" :key="index">{{item}}</p></details>
    <div v-if="loading && !dataGraph.nodes.length" class="kg-empty" role="status"><span class="kg-spinner"></span>正在读取图谱与学习证据…</div>
    <div v-else-if="!dataGraph.nodes.length" class="kg-empty"><h3>{{messages.some(message=>message.severe) ? '图谱暂不可用，请处理生成失败' : '暂无可展示的知识图谱'}}</h3><p>原有资料与学习记录不会因此丢失。请先在课程资料中检查模型配置和生成结果。</p><button @click="$emit('documents')">打开课程资料</button></div>
    <template v-else>
      <div class="kg-controls">
        <div class="kg-tabs" aria-label="图谱视图"><button :aria-pressed="view==='course'" @click="view='course'">课程图谱</button><button :aria-pressed="view==='learner'" @click="view='learner'">学生画像</button></div>
        <label class="kg-search">搜索知识点<input v-model="query" type="search" placeholder="名称或别名，例如反向传播" @keydown.enter.prevent="matches[0] && choose(matches[0].id,true)"></label>
        <label v-if="view==='learner'" class="kg-filter">认知状态<select v-model="stateFilter" aria-label="认知状态"><option value="">全部状态</option><option v-for="(label,state) in states" :key="state" :value="state">{{label}}</option></select></label>
      </div>
      <div v-if="searchActive" class="kg-search-results" aria-live="polite"><span>找到 {{matches.length}} 个知识点（其他节点淡化保留上下文）</span><button v-for="node in matches" :key="node.id" @click="focusPath=false;choose(node.id,true)">{{node.label}}</button><button @click="query='';stateFilter=''">清除筛选</button></div>
      <fieldset class="kg-relations"><legend>显示关系（可多选）</legend><label v-for="(relation,type) in relations" :key="type" :title="relation.description"><input type="checkbox" v-model="relationTypes" :value="type"><span class="kg-line-sample" :style="{'--edge-color':relation.color,'--edge-style':type==='prerequisite'?'solid':'dashed'}"></span>{{relation.label}} {{counts[type]}}</label><label class="kg-focus"><input type="checkbox" v-model="focusPath">仅看选中点的先修／后续路径</label></fieldset>
      <p v-if="view==='learner'" class="kg-learner-summary">{{profile?.behavior?.messages ?? 0}} 轮对话 · {{profile?.behavior?.checkpoint_passed ?? 0}} 个通过检查点。总览节点不计入以下状态统计。</p>
      <div v-if="view==='learner'" class="kg-state-legend" aria-label="认知状态图例"><button v-for="(label,state) in states" :key="state" :class="'kg-badge state-'+state" :aria-pressed="stateFilter===state" @click="stateFilter=stateFilter===state?'':state">{{label}} {{stateCounts[state]}}</button><span>分数≠掌握概率；待评估≠不会。</span></div>
      <div class="kg-canvas-toolbar"><span aria-live="polite">{{drawing.nodes.length}} / {{dataGraph.nodes.length}} 节点 · {{drawing.edges.length}} / {{dataGraph.edges.length}} 关系</span><div><button aria-label="缩小图谱" @click="zoom(.8)">−</button><output aria-label="图谱缩放比例">{{Math.round(scale*100)}}%</output><button aria-label="放大图谱" @click="zoom(1.25)">＋</button><button @click="fit(true)">适应窗口</button><button @click="zoom(1/scale)">100%</button><button ref="expandButton" :aria-pressed="expanded" @click="toggleExpanded">{{expanded ? '退出大图' : '展开大图'}}</button></div></div>
      <p v-if="drawing.cycle" class="kg-alert is-error" role="alert">先修关系存在环或被环阻塞的节点；布局仅供审阅，请先修正依赖。</p>
      <div ref="viewport" class="kg-viewport" tabindex="0" aria-label="可滚动图谱画布，可拖动空白平移；使用缩放按钮放大" @wheel="wheel" @pointerdown="panStart" @pointermove="panMove" @pointerup="panEnd" @pointercancel="panEnd" @lostpointercapture="panEnd">
        <svg ref="canvas" :width="drawing.width*scale" :height="drawing.height*scale" :viewBox="'0 0 '+drawing.width+' '+drawing.height" role="group" :aria-label="view==='learner'?'知识依赖与认知状态图':'课程知识依赖图'">
          <defs><marker v-for="(relation,type) in relations" :key="type" :id="'kg-arrow-'+type" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 Z" :fill="relation.color"/></marker></defs>
          <text v-if="drawing.hasDependencies" x="28" y="24" class="kg-group-label">学习依赖 · 沿箭头由基础走向后续</text>
          <text v-if="drawing.hasIndependent && !focusPath" x="28" :y="drawing.independentTop-16" class="kg-group-label">暂无强先修连线的节点 · 不等于没有组成或相关关系</text>
          <g v-for="edge in drawing.edges" :key="edge.key" :class="{'kg-edge-muted':edgeMuted(edge),'kg-edge-selected':selectedEdge===edge.key}">
            <path :d="edgePath(edge)" fill="none" :stroke="relations[edge.type].color" :stroke-dasharray="relations[edge.type].dash" stroke-width="1.7" :marker-end="edge.type==='related'?null:'url(#kg-arrow-'+edge.type+')'"/>
            <path :d="edgePath(edge)" class="kg-edge-hit" role="button" tabindex="0" :aria-label="edgeTitle(edge)" @click="selectedEdge=edge.key" @keydown.enter.prevent="selectedEdge=edge.key" @keydown.space.prevent="selectedEdge=edge.key"><title>{{edgeTitle(edge)}}：{{edge.reason || '原因待审阅'}}</title></path>
          </g>
          <g v-for="node in drawing.nodes" :key="node.id" :data-concept="node.id" role="button" tabindex="0" :aria-label="title(node)" :aria-pressed="active?.id===node.id" :class="['kg-node',view==='learner'?'state-'+state(node):'',{'is-selected':active?.id===node.id,'is-overview':node.kind==='overview','is-muted':nodeMuted(node)}]" @click="choose(node.id)" @keydown.enter.prevent="choose(node.id)" @keydown.space.prevent="choose(node.id)">
            <title>{{title(node)}}</title><rect :x="node.x" :y="node.y" width="212" height="92" rx="12"/>
            <text :x="node.x+14" :y="node.y+23" class="kg-node-label"><tspan>{{labelLines(node.label)[0]}}</tspan><tspan :x="node.x+14" dy="17">{{labelLines(node.label)[1]}}</tspan></text>
            <text :x="node.x+14" :y="node.y+62" class="kg-node-status">{{view==='learner' ? states[state(node)]+(node.mastery==null?'':' · '+node.mastery+'分') : node.stage?'用于第 '+node.stage+' 阶段':node.kind==='overview'?'◈ 总览节点':'知识概念'}}</text>
            <text :x="node.x+14" :y="node.y+80" class="kg-node-evidence">{{view==='learner' ? (strengths[node.evidence_strength] || '证据待核对')+(node.readiness==='blocked'?' · 先修待验证':'') : node.kind==='overview'?'结合下位知识理解':'点击查看定义与关系依据'}}</text>
          </g>
        </svg>
      </div>
      <p class="kg-canvas-hint">拖动空白处平移；触屏可滚动，Ctrl / ⌘ + 滚轮缩放。{{scale<.55?'当前为全图总览，放大后可清晰阅读节点。':''}} 先修：基础 → 后续；组成：部分 → 整体；特化：具体 → 一般；相关：无方向。</p>
      <article v-if="edge" class="kg-edge-detail" aria-label="关系依据"><div><h3>{{edgeTitle(edge)}}</h3><button @click="selectedEdge=''" aria-label="关闭关系详情">关闭</button></div><p>{{edge.reason || '此关系尚无原因说明，请结合资料审阅。'}}</p><p class="kg-muted">依据类型：{{origin(edge)}}。引用可定位不等于关系已获专家确认。</p><button :disabled="!refs(edge.sources).length" @click="sources(edge.sources)">查看关系引用</button><button @click="choose(edge.from,true)">定位起点</button><button @click="choose(edge.to,true)">定位终点</button></article>
      <article v-if="active" class="kg-details" aria-label="知识点详情">
        <div class="kg-detail-heading"><div><span class="kg-eyebrow">{{active.kind==='overview'?'上位／情境总览 · 不宜仅凭此节点判断掌握':'当前知识点'}}</span><h3>{{active.label}}</h3></div><button :disabled="!refs(active.sources).length" @click="sources(active.sources)">查看原文依据</button></div>
        <p v-if="active.need"><strong>第 {{active.stage}} 阶段为什么要学</strong>　{{active.need}}</p>
        <blockquote v-if="active.quote">原文依据 · 片段 {{active.quote_chunk}}　{{active.quote}}</blockquote>
        <p>{{active.summary || '当前图谱未提供定义，请核对原文。'}}</p>
        <div class="kg-detail-grid">
          <section><h4>为什么学它 · 关系与依据</h4><p v-if="!links.length" class="kg-muted">尚无关系，请结合原文检查依赖覆盖，而不是默认不需要基础。</p><div v-for="link in links" :key="link.key" class="kg-relation-row"><button @click="choose(link.from===active.id?link.to:link.from,true)">{{relationLabel(link)}}</button><button class="kg-text-button" @click="selectedEdge=link.key">查看原因与引用</button></div></section>
          <section v-if="view==='learner'" aria-label="知识点评估"><h4>我目前知道什么 · 证据支持</h4><p><span :class="'kg-badge state-'+state(active)">{{states[state(active)]}}</span> {{active.mastery==null?'尚未计分':active.mastery+' / 100'}} · {{active.evidence_count || 0}} 条有效证据</p><p>{{strengths[active.evidence_strength] || '证据待核对'}} · {{active.readiness==='blocked'?'先修知识尚待验证':'可以开始诊断学习'}}</p><p class="kg-muted">这是规则评分，不是掌握概率。来源核对题不计概念掌握。</p><p v-if="active.pending_assessments?.length">{{active.pending_assessments.length}} 次评估待完成，原作答已保留。</p><p v-if="active.prerequisite_gaps?.length">先修缺口：<button v-for="id in active.prerequisite_gaps" :key="id" class="kg-text-button" @click="choose(id,true)">{{dataGraph.nodes.find(node=>node.id===id)?.label || id}}</button></p><template v-if="active.assessment"><p>{{active.assessment.feedback}}</p><blockquote>{{active.assessment.quote}}</blockquote><button v-if="refs(active.assessment.citations).length" @click="sources(active.assessment.citations)">查看评估参考原文</button></template><p v-else class="kg-muted">暂无可评分证据，可通过解释、应用或代码推理提供证据。</p></section>
          <section><h4>下一步 · 回到学习任务</h4><p>{{active.recommendation || '先检查先修基础，再阅读定义并解释原因，通过对应学习任务验证理解。'}}</p><button class="kg-primary" @click="$emit('learn',active.id)">进入对应学习任务</button><p class="kg-muted">将查找已有项目的小节；不会自动调用模型或新建项目，锁定小节仍保留先修限制。</p></section>
        </div>
        <details v-if="view==='learner' && active.evidence_history?.length" class="kg-history"><summary>查看证据历史与排除理由（{{active.evidence_history.length}}）</summary><article v-for="(entry,index) in active.evidence_history" :key="index"><div><strong>{{exclusion(entry)}}</strong> · {{entry.score ?? '未计分'}} · {{date(entry.created)}} · {{({dialogue:'对话',checkpoint:'检查点',exercise:'练习'})[entry.origin] || '学习记录'}} · {{({explanation:'概念解释',application:'应用推理',transfer:'迁移推理',code_reasoning:'代码推理',source_lookup:'来源核对',misconception:'概念误解'})[entry.evidence_kind] || '类型待核对'}}</div><blockquote>{{entry.quote}}</blockquote><p>{{entry.feedback}}</p><button v-if="refs(entry.citations).length" @click="sources(entry.citations)">查看对应课程原文</button></article></details>
      </article>
    </template>
  </section>`,
};
