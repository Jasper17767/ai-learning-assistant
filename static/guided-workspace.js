import {ReplyMetrics, ThinkingIndicator} from './model-ui.js';

const paths = {
  panel: 'M3 4h18v16H3z M9 4v16 M6 8v4',
  project: 'M5 3h14v18H5z M8 7h8 M8 11h5 M8 16l2 2 5-5',
  plus: 'M12 5v14 M5 12h14', down: 'm6 9 6 6 6-6', check: 'm5 12 4 4L19 6',
  lock: 'M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3',
  book: 'M12 5C8 2 4 3 3 4v15c3-1 6-1 9 1 3-2 6-2 9-1V4c-1-1-5-2-9 1z M12 5v15',
  chat: 'M3 4h18v14H9l-6 3V4z M7 9h10 M7 13h6', code: 'm8 6-6 6 6 6 M16 6l6 6-6 6 M14 3l-4 18',
  spark: 'm12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5z',
  file: 'M14 3H5v18h15V9l-6-6z M14 3v6h6 M8 13h8 M8 17h5',
  send: 'M12 19V5 m-6 6 6-6 6 6', arrow: 'M5 12h14 m-5-5 5 5-5 5',
  play: 'm8 4 12 8-12 8V4z', more: 'M4 12h1 M11 12h1 M18 12h1',
  close: 'm6 6 12 12 M6 18 18 6', terminal: 'm4 6 6 6-6 6 M13 18h7',
  chart: 'M4 4v16h17 M8 15l4-5 4 2 4-6', history: 'M3 11a9 9 0 1 1 2 7 M3 5v6h6 M12 7v5l3 2',
  refresh: 'M3 11a9 9 0 0 1 15-6l3 3 M21 2v6h-6 M21 13a9 9 0 0 1-15 6l-3-3 M3 22v-6h6',
};
const WorkIcon = {props: ['name'], computed: {path() { return paths[this.name] || paths.file; }},
  template: '<svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path :d="path"/></svg>'};

export const escapeText = text => String(text).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
export function highlightPython(code) {
  const tokens = /(#[^\n]*|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|\b(?:import|from|class|def|return|super|if|else|elif|for|while|in|as|with|None|True|False|pass|try|except|raise|and|or|not|is|lambda|yield)\b|\b\d+(?:\.\d+)?\b|\b(?:torch|nn|self|Conv2d|MaxPool2d|Module|Linear)\b)/g;
  let html = '', last = 0;
  for (const match of String(code).matchAll(tokens)) {
    const token = match[0];
    const kind = token.startsWith('#') ? 'comment' : /^['"]/.test(token) ? 'string' : /^\d/.test(token) ? 'number'
      : /^(torch|nn|self|Conv2d|MaxPool2d|Module|Linear)$/.test(token) ? 'name' : 'keyword';
    html += escapeText(code.slice(last, match.index)) + '<span class="py-' + kind + '">' + escapeText(token) + '</span>';
    last = match.index + token.length;
  }
  return html + escapeText(code.slice(last)) + '\n';
}
export function renderLearningText(text) {
  // Escape everything first. Only our own fixed markup reaches v-html.
  const inline = value => escapeText(value).replace(/`([^`]+)`|\*\*([^*]+)\*\*/g,
    (_, code, strong) => code !== undefined ? '<code>' + code + '</code>' : '<strong>' + strong + '</strong>');
  return String(text || '').split(/(```[\s\S]*?```)/g).map(part => {
    if (part.startsWith('```')) return '<pre><code>' + escapeText(part.slice(3, -3).replace(/^[\w+-]*\n/, '')) + '</code></pre>';
    return part.split(/\n\s*\n/).filter(s => s.trim()).map(block => '<p>' + block.split('\n').map(inline).join('<br>') + '</p>').join('');
  }).join('');
}

export const GuidedWorkspace = {
  components: {WorkIcon, ReplyMetrics, ThinkingIndicator},
  props: {courseId: Number, courseName: String, api: Function, focusConcept: String},
  emits: ['new-project', 'documents', 'project-title', 'profile'],
  data: () => ({sessions: [], documents: [], sid: 0, state: null, legacy: [], legacyMode: false,
    busy: false, error: '', notice: '', pane: 'dialogue', creating: false, title: '', goal: '', selectedDocs: [],
    input: '', drafts: {}, selectedFile: 0, entry: '', simulationInput: '', attached: null, simulation: null,
    pendingRequest: null, fileName: '', sending: false, deleteSection: null, transientBranch: null,
    collapsed: false, treeHidden: false, view: 'split', simulationOpen: false, optionsOpen: false,
    moreOpen: false, pickerOpen: false, selectedSources: [], cursor: {line: 1, column: 1},
    filePositions: {}, followLatest: true, split: 52, dragging: false, selectionAttachment: null, reviewReturn: false}),
  computed: {
    active() { return this.state?.sections?.find(s => s.id === this.state.active_section); },
    activeTask() { return this.state?.current_task; },
    taskActions() { return this.state?.task_actions || []; },
    file() { return this.state?.files?.find(f => f.id === this.selectedFile); },
    code() { return this.file ? this.drafts[this.file.id]?.content ?? this.file.content : ''; },
    dirty() { return (this.state?.files || []).some(f => this.drafts[f.id] && this.drafts[f.id].content !== f.content); },
    ready() { return this.state?.status === 'ready'; },
    labels() { return Object.fromEntries((this.state?.concepts || []).map(n => [n.id, n.label])); },
    simulationStale() { return this.simulation && (this.dirty || this.simulation.workspace_version !== this.state?.workspace_version); },
    orphanDrafts() { return Object.entries(this.drafts).filter(([id]) => !this.state?.files.some(f => f.id === Number(id))); },
    fileConflict() { return this.file && this.drafts[this.file.id] && this.drafts[this.file.id].revision !== this.file.revision; },
    projectTitle() { return this.sessions.find(s => s.id === this.sid)?.title || '选择学习项目'; },
    completedCount() { return this.state?.sections.filter(s => s.status === 'done').length || 0; },
    activeIndex() { return (this.state?.sections.findIndex(s => s.id === this.state.active_section) ?? -1) + 1; },
    highlighted() { return highlightPython(this.code); },
    lineNumbers() { return this.code.split('\n').map((_, i) => i + 1).join('\n'); },
    editorStyle() { return {minHeight: this.code.split('\n').length * 23 + 28 + 'px',
      minWidth: Math.max(1, ...this.code.split('\n').map(line => line.replace(/\t/g, '    ').length)) * 8.45 + 30 + 'px'}; },
    draftKey() { return 'guided-draft:' + (sessionStorage.getItem('learningToken') || '').slice(-12) + ':' + this.courseId + ':' + this.sid; },
  },
  methods: {
    async openConcept() {
      if (!this.focusConcept) return;
      const matches = (this.state?.sections || []).filter(section => section.concept_ids?.includes(this.focusConcept));
      const target = matches.find(section => section.status !== 'done' && section.status !== 'locked') || matches[0];
      if (!target) {
        this.notice = '当前项目没有对应知识点的小节，请选择已有的其他学习项目，或核对课程资料。未自动新建项目。';
      } else if (target.status === 'locked') {
        this.notice = '“' + target.title + '”的先修小节尚未完成，请先从当前可学习的小节补齐基础。';
      } else if (this.state.active_section === target.id) {
        this.notice = '已定位到对应小节：“' + target.title + '”。';
      } else {
        await this.activate(target);
      }
    },
    renderText: renderLearningText,
    taskLabel(status) { return {not_started:'待开始',editing:'编辑中',locked:'先修待完成',needs_changes:'需要修改',needs_review:'代码已变化，待复核',awaiting_explanation:'实现已核对，待解释验证',passed:'已通过',unavailable:'待重试评审'}[status] || '待检查'; },
    async prepareProject() { this.apply(await this.api(this.url('/project-plan'), 'POST', {version:this.state.version})); },
    async chooseTask(task) {
      this.apply(await this.api(this.url('/tasks/'+encodeURIComponent(task.id)+'/activate'), 'POST', {version:this.state.version}));
      this.$refs.projectDialog?.close(); this.pane='dialogue'; this.notice='当前任务：'+task.title+'。'+task.objective;
    },
    async executeWorkspaceAction(action) {
      if (action.kind === 'review_task') { await this.checkWork(action.task_id); return; }
      const response = await this.api(this.url('/workspace-actions/execute'), 'POST', {
        action_id:action.id, workspace_version:this.state.workspace_version,
      });
      this.apply(response.state); this.view='split'; this.pane='code'; this.treeHidden=false;
      await this.selectFile(response.file_id);
      this.locate(response.path,response.line); this.notice=response.notice;
    },
    async checkWork(taskId = null, whole = false) {
      if (this.pendingRequest) throw Error('请先确认或重试上一条请求，再提交新的检查。');
      const request={request_id:crypto.randomUUID(), content:'', kind:whole?'project_review':'task_review',
        task_id:whole?null:(taskId || this.activeTask?.id), simulation_id:null};
      if (!whole && !request.task_id) throw Error('请先选择当前代码任务。');
      await this.sendRequest(request);
      this.reviewReturn=true;
      this.notice='检查反馈已写入学习对话，读取的是提交时保存的项目快照。';
    },
    async attachSelection() {
      const editor=this.$refs.editor;
      if (!editor || editor.selectionStart===editor.selectionEnd) throw Error('请先在编辑器中选中需要讨论的代码。');
      const start=editor.selectionStart,end=editor.selectionEnd,original=this.code,fileId=this.file.id;
      if (end-start>6000) throw Error('一次最多引用6000字符，请缩小选择范围。');
      await this.saveAll();
      const file=this.state.files.find(f=>f.id===fileId);
      if (!file || file.content!==original) throw Error('代码版本已变化，请重新选择。');
      this.selectionAttachment={file_id:fileId,revision:file.revision,start,end,path:file.path};
      this.pane='dialogue';this.view='split';this.moreOpen=false;
      this.$nextTick(()=>this.$refs.input?.focus());
    },
    openDialog(ref) { this.moreOpen = false; this.$nextTick(() => { const dialog = this.$refs[ref]; if (dialog && !dialog.open) dialog.showModal(); }); },
    dismissMenus(event) {
      if (!event.target.closest('.guided-more-anchor')) this.moreOpen = false;
      if (!event.target.closest('.guided-project-menu,.guided-project-heading')) this.pickerOpen = false;
    },
    openCreate() {
      this.pickerOpen = false;
      return this.perform(async () => {
        await this.refreshList();
        if (!this.documents.length) {
          this.$emit('documents');
          this.notice = '先填写学习目标，自动准备资料与图谱，再创建学习对话。';
          return;
        }
        this.creating = true; this.openDialog('createDialog');
      });
    },
    sectionHasHistory(section) { return (this.state?.turns || []).some(turn => turn.section_id === section.id); },
    requestDeleteSection(section) {
      if (this.busy || this.pendingRequest || !this.sectionHasHistory(section)) return;
      this.error = '';
      this.deleteSection = {id:section.id, title:section.title, sessionId:this.sid, version:this.state.version};
      this.openDialog('deleteSectionDialog');
    },
    async deleteSectionHistory() {
      const target = this.deleteSection;
      if (!target || this.pendingRequest) throw Error('请先处理待重试的请求，再删除对话记录。');
      const value = await this.api('/sessions/' + target.sessionId + '/sections/' + encodeURIComponent(target.id) + '/messages',
        'DELETE', {version:target.version});
      if (this.sid === target.sessionId) this.apply(value);
      this.$refs.deleteSectionDialog.close(); this.deleteSection = null;
      this.notice = '已删除“' + target.title + '”的对话记录。学习路径、进度、已核验学习证据与代码保留。';
    },
    closeCreate() { this.$refs.createDialog?.close(); this.creating = false; },
    showSources(refs) { this.selectedSources = refs || []; this.openDialog('sourceDialog'); },
    showScore() { this.openDialog('scoreDialog'); },
    fileDirty(file) { return this.drafts[file.id] && this.drafts[file.id].content !== file.content; },
    async selectFile(id) {
      if (id === this.selectedFile) return;
      this.rememberPosition(); this.selectedFile = id;
      await this.$nextTick();
      const saved = this.filePositions[id]; const el = this.$refs.editor;
      if (el && saved) { el.setSelectionRange(saved.start, saved.end); el.scrollTop = saved.scrollTop; el.scrollLeft = saved.scrollLeft; }
      else if (el) { el.scrollTop = 0; el.scrollLeft = 0; el.setSelectionRange(0, 0); }
      this.syncEditor(); this.updateCursor();
    },
    rememberPosition() {
      const el = this.$refs.editor;
      if (el && this.selectedFile) this.filePositions[this.selectedFile] = {start: el.selectionStart, end: el.selectionEnd, scrollTop: el.scrollTop, scrollLeft: el.scrollLeft};
    },
    updateCursor() {
      const editor = this.$refs.editor;
      if (!editor) return;
      const lines = this.code.slice(0, editor.selectionStart).split('\n');
      this.cursor = {line: lines.length, column: lines.at(-1).length + 1};
    },
    syncEditor() {
      const editor = this.$refs.editor;
      if (!editor) return;
      if (this.$refs.highlight) { this.$refs.highlight.scrollTop = editor.scrollTop; this.$refs.highlight.scrollLeft = editor.scrollLeft; }
      if (this.$refs.numbers) this.$refs.numbers.scrollTop = editor.scrollTop;
    },
    onLogScroll() {
      const log = this.$refs.log;
      this.followLatest = !log || log.scrollHeight - log.scrollTop - log.clientHeight < 70;
    },
    async saveFromToolbar() { this.moreOpen = false; await this.saveAll(); this.notice = '项目文件已保存。'; },
    setView(value) { this.view = value; this.$nextTick(this.syncEditor); },
    startResize(event) {
      if (event.button !== 0 || innerWidth < 1100) return;
      event.preventDefault(); event.currentTarget.setPointerCapture(event.pointerId); this.dragging = true;
    },
    resize(event) {
      if (!this.dragging) return;
      const area = this.$refs.layout.getBoundingClientRect();
      const indexWidth = this.$refs.layout.querySelector('.guided-index').getBoundingClientRect().width;
      this.split = Math.max(35, Math.min(65, (event.clientX - area.left - indexWidth) / (area.width - indexWidth) * 100));
    },
    shortcut(event) {
      if (event.key === 'Tab') {
        const dialog = this.$el.querySelector('dialog[open]');
        if (dialog) {
          const focusable = [...dialog.querySelectorAll('button:not(:disabled),input:not(:disabled),textarea:not(:disabled),select:not(:disabled),summary,a[href],[tabindex="0"]')]
            .filter(el => el.getClientRects().length && getComputedStyle(el).visibility !== 'hidden');
          const target = event.shiftKey ? focusable.at(-1) : focusable[0];
          if (target && (!dialog.contains(document.activeElement) ||
              document.activeElement === (event.shiftKey ? focusable[0] : focusable.at(-1)))) {
            event.preventDefault(); target.focus();
          }
        }
      }
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's' && this.file) { event.preventDefault(); this.perform(this.saveFromToolbar); }
      if (event.key === 'Escape') { this.moreOpen = false; this.pickerOpen = false; }
    },
    url(suffix) { return '/sessions/' + this.sid + suffix; },
    async perform(fn) {
      if (this.busy) return;
      this.busy = true; this.error = ''; this.notice = '';
      try { await fn(); } catch (e) { this.error = e.message; }
      finally { this.busy = false; }
    },
    persistDraft() {
      if (!this.sid || this.legacyMode) return;
      try { sessionStorage.setItem(this.draftKey, JSON.stringify({drafts: this.drafts, input: this.input, pendingRequest: this.pendingRequest, selectionAttachment:this.selectionAttachment})); }
      catch { this.error = '浏览器草稿保存失败，请及时保存文件到服务器。'; }
    },
    restoreDraft() {
      try {
        const saved = JSON.parse(sessionStorage.getItem(this.draftKey) || '{}');
        this.drafts = saved.drafts || {}; this.input = saved.input || ''; this.pendingRequest = saved.pendingRequest || null;
        this.selectionAttachment = saved.selectionAttachment || null;
      } catch { this.drafts = {}; }
    },
    apply(value) {
      this.state = value;
      if (!value.files.some(f => f.id === this.selectedFile)) this.selectedFile = value.files[0]?.id || 0;
      if (!value.files.some(f => f.path === this.entry)) this.entry = value.files[0]?.path || '';
      if (!this.simulation) this.simulation = value.simulations.at(-1) || null;
      for (const id of Object.keys(this.drafts)) {
        const saved = value.files.find(f => f.id === Number(id));
        if (saved && saved.content === this.drafts[id].content) delete this.drafts[id];
        if (!saved) {
          // A removed file's local text remains recoverable from the browser draft.
          this.notice = '部分文件已在其他窗口删除；浏览器草稿仍保留，可复制到新文件。';
        }
      }
      this.$nextTick(this.syncEditor);
    },
    async refreshList() {
      [this.sessions, this.documents] = await Promise.all([
        this.api('/courses/' + this.courseId + '/sessions'), this.api('/courses/' + this.courseId + '/documents'),
      ]);
      this.selectedDocs = this.selectedDocs.filter(id => this.documents.some(d => d.id === id));
      if (!this.selectedDocs.length) this.selectedDocs = this.documents.map(d => d.id);
    },
    async choose(sid) {
      this.persistDraft();
      const session = this.sessions.find(s => s.id === sid);
      this.sid = sid; this.state = null; this.legacy = []; this.drafts = {}; this.input = '';
      this.selectedFile = 0; this.simulation = null; this.attached = null; this.pendingRequest = null;
      this.selectionAttachment=null;this.reviewReturn=false;this.transientBranch=null;
      this.legacyMode = !session?.guided;
      this.pickerOpen = false; this.filePositions = {}; this.followLatest = true;
      if (this.legacyMode) this.legacy = await this.api(this.url('/messages'));
      else {
        this.restoreDraft();
        this.apply(await this.api(this.url('/learning-state')));
      }
      this.pane = 'dialogue';
      this.simulationOpen = false;
      this.$emit('project-title', session?.title || '');
      await this.openConcept();
      this.$nextTick(this.scrollEnd);
    },
    async refresh() {
      await this.refreshList();
      if (this.sid && !this.legacyMode) this.apply(await this.api(this.url('/learning-state')));
    },
    async create() {
      const created = await this.api('/guided/sessions', 'POST', {course_id: this.courseId,
        content: this.title.trim(), goal: this.goal.trim(), document_ids: this.selectedDocs});
      await this.refreshList();
      await this.choose(created.id);
      this.closeCreate();
      this.apply(await this.api(this.url('/guided/initialize'), 'POST'));
    },
    async initialize() { this.apply(await this.api(this.url('/guided/initialize'), 'POST')); },
    async activate(section) {
      if (section.status === 'locked') return;
      this.apply(await this.api(this.url('/sections/activate'), 'POST', {section_id: section.id, version: this.state.version}));
      this.pane = 'dialogue';
      this.notice = '已进入“' + section.title + '”。' + (section.problem || '可以回答本节目标，或提出你遇到的问题。');
    },
    edit(event) {
      if (!this.file) return;
      this.drafts[this.file.id] = {content: event.target.value, revision: this.drafts[this.file.id]?.revision ?? this.file.revision};
      this.persistDraft();
      this.$nextTick(() => { this.syncEditor(); this.updateCursor(); });
    },
    indent(event) {
      event.preventDefault();
      const el = event.target, start = el.selectionStart, end = el.selectionEnd;
      el.value = el.value.slice(0, start) + '    ' + el.value.slice(end);
      this.edit(event);
      this.$nextTick(() => { el.selectionStart = el.selectionEnd = start + 4; });
    },
    async saveAll() {
      const dirty = (this.state?.files || []).filter(f => this.drafts[f.id] && this.drafts[f.id].content !== f.content);
      for (const file of dirty) {
        const draft = this.drafts[file.id];
        const state = await this.api(this.url('/files/' + file.id), 'PUT', {
          path: file.path, content: draft.content, revision: draft.revision,
        });
        if (this.drafts[file.id]?.content === draft.content) delete this.drafts[file.id];
        this.apply(state); this.persistDraft();
      }
    },
    async newFile() {
      const state = await this.api(this.url('/files'), 'POST', {path: this.fileName.trim(), content: ''});
      this.apply(state); this.selectedFile = state.files.find(f => f.path === this.fileName.trim())?.id || this.selectedFile;
      this.fileName = '';
      this.$refs.fileDialog?.close();
      this.$nextTick(this.syncEditor);
    },
    async rename() {
      if (!this.file) return;
      const name = prompt('新的 Python 相对路径（请同步核对相关 import）', this.file.path);
      if (!name || name === this.file.path) return;
      await this.saveAll();
      this.apply(await this.api(this.url('/files/' + this.file.id), 'PUT', {
        path: name, content: this.file.content, revision: this.file.revision,
      }));
    },
    async remove() {
      const file = this.file;
      if (!file || !confirm('删除 ' + file.path + '？请确认已保留需要的代码。')) return;
      const state = await this.api(this.url('/files/' + file.id), 'DELETE', {revision: file.revision});
      delete this.drafts[file.id]; this.apply(state); this.persistDraft();
    },
    async resolveConflict() {
      await this.refresh();
      if (!confirm('请先核对服务器文件与本地草稿。确认后，将使用当前服务器版本保存你的本地草稿。')) return;
      for (const file of this.state.files) if (this.drafts[file.id]) this.drafts[file.id].revision = file.revision;
      await this.saveAll();
    },
    async copyCode() {
      await navigator.clipboard.writeText(this.code);
      this.notice = '已复制当前文件内容。';
    },
    download() {
      if (!this.file) return;
      const blob = new Blob([this.code], {type: 'text/x-python;charset=utf-8'}), url = URL.createObjectURL(blob);
      const a = document.createElement('a'); a.href = url; a.download = this.file.path.split('/').at(-1); a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    },
    async simulate() {
      this.simulationOpen = true;
      this.pane = 'code'; this.view = 'split';
      await this.saveAll();
      this.simulation = await this.api(this.url('/simulations'), 'POST', {request_id: crypto.randomUUID(), entry: this.entry,
        inputs: this.simulationInput, workspace_version: this.state.workspace_version});
      this.pane = 'code';
    },
    attachSimulation() {
      if (this.simulationStale) return;
      this.attached = this.simulation.id; this.pane = 'dialogue';
      this.view = 'split';
      this.notice = '模拟结果已附在下一轮消息中，请说明你的判断或问题。';
      this.$nextTick(() => this.$refs.input?.focus());
    },
    async send(retry = null) {
      if (!this.ready || (!retry && !this.input.trim())) return;
      const request = retry ? {request_id: retry.request_id, content: retry.student_text ?? retry.question, simulation_id: retry.simulation_id,
        kind:retry.kind || 'message',task_id:Object.hasOwn(retry,'request_task_id')?retry.request_task_id:retry.task_id,selection:retry.selection}
        : this.pendingRequest || {request_id: crypto.randomUUID(), content: this.input.trim(), simulation_id: this.attached,
          kind:'message',task_id:this.activeTask?.id,selection:this.selectionAttachment?{...this.selectionAttachment,path:undefined}:null};
      await this.sendRequest(request);
    },
    async sendRequest(request) {
      if (this.sending) return;
      this.sending = true;
      try {
        await this.saveAll();
        if (request.selection && this.state.files.find(f=>f.id===request.selection.file_id)?.revision!==request.selection.revision)
          throw Error('引用的代码选区版本已变化，请移除附件并重新选择。');
        this.pendingRequest = request; this.persistDraft();
        this.$nextTick?.(() => this.scrollEnd());
        this.apply(await this.api(this.url('/guided/messages'), 'POST', {...request,
          version: this.state.version, workspace_version: this.state.workspace_version}));
        this.transientBranch = this.state.ephemeral_branch || null;
        if (this.transientBranch && this.transientBranch.status !== 'model') {
          this.persistDraft();
          return;
        }
        if (!request.kind || request.kind==='message') { this.input=''; this.attached=null;this.selectionAttachment=null; }
        this.pendingRequest = null; this.persistDraft();
        const follow = this.followLatest;
        this.$nextTick(() => { if (follow) this.scrollEnd(); });
      } finally { this.sending = false; }
    },
    async resend() { await this.send({...this.pendingRequest, question:this.pendingRequest.content, student_text:this.pendingRequest.content}); },
    cancelPending() {
      this.pendingRequest = null; this.persistDraft();
      this.notice = '已清除本地重试请求；可刷新核对已保存的消息后继续。';
    },
    scrollEnd() { const log = this.$refs.log; if (log) log.scrollTop = log.scrollHeight; this.followLatest = true; },
    locate(path, line = 1) {
      const file = this.state?.files.find(f => f.path === path);
      if (!file) { this.notice = '该文件尚未创建，请在代码区域新建 ' + path; return; }
      this.selectFile(file.id); this.pane = 'code'; this.view = 'split';
      this.$nextTick(() => {
        const editor = this.$refs.editor;
        if (!editor) return;
        const offset = this.code.split('\n').slice(0, line - 1).reduce((n, s) => n + s.length + 1, 0);
        editor.focus(); editor.setSelectionRange(offset, offset); editor.scrollTop = Math.max(0, (line - 3) * 23);
        this.syncEditor(); this.updateCursor();
      });
    },
    labelAction(action) { return {clarify: '目标澄清', diagnose: '理解诊断', explain: '讲解', code: '代码任务', debug: '调试', verify: '能力验证', review: '复习'}[action] || '引导'; },
    preventExit(event) { if (this.dirty) { event.preventDefault(); event.returnValue = ''; } },
  },
  async mounted() {
    window.addEventListener('beforeunload', this.preventExit);
    window.addEventListener('keydown', this.shortcut);
    await this.perform(async () => {
      await this.refreshList();
      const last = this.sessions.filter(s => s.guided).at(-1);
      if (last) await this.choose(last.id);
      else if (this.focusConcept) this.notice = '尚无已有学习项目。请先创建学习对话并选择课程资料；本次未自动调用模型或创建项目。';
    });
  },
  beforeUnmount() { this.persistDraft(); window.removeEventListener('beforeunload', this.preventExit); window.removeEventListener('keydown', this.shortcut); },
  template: `
  <section class="guided-workspace" :class="{'index-collapsed':collapsed,'focus-dialogue':view==='dialogue','focus-code':view==='code','is-dragging':dragging}" :data-pane="pane" :style="{'--chat-share':split+'fr','--code-share':(100-split)+'fr'}" aria-label="引导式学习工作台" @pointerdown="dismissMenus">
    <nav class="guided-mobile" aria-label="工作台面板">
      <button v-for="(label,key) in {index:'目录',dialogue:'学习对话',code:'代码与模拟'}" :key="key" :aria-pressed="pane===key" @click="pane=key;$nextTick(syncEditor)"><work-icon :name="key==='index'?'panel':key==='code'?'code':'chat'"/>{{label}}</button>
    </nav>
    <div v-if="error" class="guided-alert" role="alert"><span>{{error}}</span><button :disabled="busy" @click="perform(refresh)">刷新状态</button><button v-if="dirty" :disabled="busy" @click="perform(resolveConflict)">核对版本后保存草稿</button></div>
    <div v-if="notice" class="guided-notice" role="status"><span>{{notice}}</span><button class="guided-icon" @click="notice=''" aria-label="关闭提示"><work-icon name="close"/></button></div>
    <div ref="layout" class="guided-layout">
      <aside class="guided-index" aria-label="学习目录">
        <div class="guided-project-heading">
          <button class="guided-project-switch" :aria-expanded="pickerOpen" :disabled="busy" @click="pickerOpen=!pickerOpen"><span class="guided-project-icon"><work-icon name="project"/></span><span class="guided-project-label">{{projectTitle}}<small>项目学习工作区</small></span><work-icon name="down"/></button>
          <button class="guided-icon guided-collapse" @click="collapsed=!collapsed" :aria-label="collapsed?'展开学习目录':'收起学习目录'" :title="collapsed?'展开学习目录':'收起学习目录'"><work-icon name="panel"/></button>
        </div>
        <div v-if="pickerOpen" class="guided-project-menu">
          <p class="guided-muted">学习记录</p><button v-for="s in sessions.filter(s=>s.guided)" :key="s.id" :disabled="busy" :class="{'is-selected':sid===s.id}" @click="perform(()=>choose(s.id))">{{s.title}}<work-icon v-if="sid===s.id" name="check"/></button>
        </div>
        <div class="guided-index-content">
          <button class="guided-new" :disabled="busy" @click="$emit('new-project')"><work-icon name="plus"/>新建项目</button>
          <div class="guided-section-label"><span>项目阶段</span><small>{{state?.sections.length ? activeIndex+' / '+state.sections.length : '待开始'}}</small></div>
          <div class="guided-lessons">
            <p v-if="!sid" class="guided-muted">填写学习目标，自动搜集课程资料后开始学习。</p>
            <div v-for="(s,i) in state?.sections || []" :key="s.id" class="guided-section-row">
            <button class="guided-section" :class="{'is-selected':state.active_section===s.id,'is-done':s.status==='done','is-locked':s.status==='locked'}" :disabled="busy || s.status==='locked'" :aria-current="state.active_section===s.id?'step':null" @click="perform(()=>activate(s))">
              <span class="guided-step-number"><work-icon v-if="s.status==='done'" name="check"/><work-icon v-else-if="s.status==='locked'" name="lock"/><template v-else>{{String(i+1).padStart(2,'0')}}</template></span>
              <span class="guided-step-title">{{s.title}}<small>{{s.needs_review?'建议复习':s.status==='done'?'已完成':s.status==='locked'?'待解锁':state.active_section===s.id?(s.coverage?'学习中 · 掌握度 '+s.score+'/100':'学习中 · 待诊断'):'可学习'}}</small><span v-if="state.active_section===s.id && s.coverage" class="guided-step-meter"><i :style="{width:s.score+'%'}"></i></span></span>
            </button>
            <button class="guided-section-delete" :disabled="busy || !!pendingRequest || !sectionHasHistory(s)" :aria-label="'删除“'+s.title+'”的对话记录'" :title="pendingRequest?'请先处理待重试请求':sectionHasHistory(s)?'删除本节对话记录':'本节暂无对话记录'" @click.stop="requestDeleteSection(s)"><work-icon name="close"/></button>
            </div>
          </div>
          <div class="guided-index-footer"><div v-if="state?.sections.length" class="guided-overall"><div><span>本次学习进度</span><span>{{completedCount}} / {{state.sections.length}} 小节</span></div><div class="guided-overall-meter"><i :style="{width:100*completedCount/state.sections.length+'%'}"></i></div></div>
            <button @click="openDialog('historyDialog')"><work-icon name="history"/>历史学习记录</button><button :disabled="busy" @click="perform(refresh)"><work-icon name="refresh"/>刷新学习状态</button><button title="搜集课程资料、生成图谱与查看来源" @click="$emit('documents')"><work-icon name="book"/>资料与图谱</button><p>每一步理解，都会让项目更进一步。</p>
          </div>
        </div>
      </aside>
      <main class="guided-dialogue">
        <header class="guided-head"><div class="guided-heading-text"><div class="guided-eyebrow">学习对话{{active?' / 第 '+String(activeIndex).padStart(2,'0')+' 小节':''}}</div><h2>{{active?.title || (legacyMode?'历史学习记录':'从项目目标开始学习')}}</h2></div><button v-if="active" class="guided-score" @click="showScore" aria-label="查看掌握度详情"><work-icon name="chart"/><span>掌握度</span><strong>{{active.coverage?active.score:'待诊断'}}<small v-if="active.coverage"> / 100</small></strong></button></header>
        <details class="pf-current" v-if="active?.problem && state.intake">
          <summary>本阶段产出 · {{active.objective}}</summary><p>{{active.problem}}</p><p>{{active.activity}}</p>
          <p v-for="item in active.criteria" :key="item">✓ {{item}}</p>
          <p>学习起点 · {{state.intake.python}} / {{state.intake.vision}} · {{state.intake.style}} · {{state.intake.pace}}</p>
          <p v-for="tip in state.intake.support" :key="tip">{{tip}}</p>
        </details>
        <div v-if="ready && !legacyMode" class="guided-task-bar"><button v-if="activeTask" @click="openDialog('projectDialog')"><work-icon name="code"/><span>当前：{{activeTask.title}}<small>{{taskLabel(activeTask.status)}}</small></span><work-icon name="down"/></button><span v-else class="guided-muted">{{state.blueprint?'先理解当前小节，再逐步完成项目代码。':'为当前项目补充代码任务计划。'}}</span><button v-if="state.blueprint" class="guided-text-button" @click="openDialog('projectDialog')">项目要求</button><button v-else class="guided-text-button" :disabled="busy" @click="perform(prepareProject)">生成项目计划</button></div>
        <div ref="log" class="guided-log" role="log" aria-label="学习对话记录" :aria-busy="busy" @scroll="onLogScroll">
          <div class="guided-chat-inner">
            <div v-if="!sid" class="guided-welcome"><span class="guided-welcome-icon"><work-icon name="spark"/></span><span class="guided-eyebrow">项目式学习</span><h2>带着一个目标，<br>逐步完成你的项目</h2><p>从你已有的理解出发，在对话与实践中发现问题、完善思路。</p><button class="guided-primary" :disabled="busy" @click="$emit('new-project')">新建项目<work-icon name="arrow"/></button><button class="guided-text-button" @click="$emit('documents')">查看项目资料</button></div>
            <template v-if="legacyMode"><p class="guided-muted">历史会话只读保留。新建学习对话即可使用项目工作区。</p><template v-for="t in legacy" :key="t.id"><article class="guided-message is-student"><div class="guided-message-author">我</div><p>{{t.question}}</p></article><article class="guided-message"><div class="guided-message-author"><span class="guided-tutor-icon"><work-icon name="spark"/></span>历史回复</div><div class="guided-rich-text" v-html="renderText(t.content)"></div><reply-metrics :metrics="t.metrics"></reply-metrics></article></template></template>
            <template v-if="state">
              <div class="guided-day-divider"><span>围绕目标，一步一步来</span></div>
              <article class="guided-message"><div class="guided-message-author"><span class="guided-tutor-icon"><work-icon name="spark"/></span>学习导师<span class="guided-action-tag">项目任务</span></div><div class="guided-rich-text" v-html="renderText(state.opening || state.goal)"></div><div v-if="taskActions.length" class="guided-workspace-actions"><button v-for="a in taskActions" :key="a.id" :disabled="busy || !!pendingRequest" @click="perform(()=>executeWorkspaceAction(a))"><work-icon :name="a.kind==='review_task'?'check':a.kind==='create_file'?'plus':'file'"/>{{a.label}}</button></div></article>
              <div v-if="!ready" class="guided-init"><p>{{state.notice || '先根据资料准备课程图谱和初始画像，再开始引导学习。'}}</p><button class="guided-primary" :disabled="busy" @click="perform(initialize)">{{busy?'正在准备课程…':'生成 / 重试初始化'}}</button></div>
              <button v-if="state.priors.length" class="guided-prior-link" @click="showScore"><work-icon name="history"/>已参考 {{state.priors.length}} 项相关历史学习证据<work-icon name="arrow"/></button>
              <template v-for="t in state.turns" :key="t.id">
                <article class="guided-message is-student"><div class="guided-message-author">{{t.kind && t.kind!=='message'?'操作 · 提交检查':'我'}}<span class="guided-action-tag">{{state.sections.find(s=>s.id===t.section_id)?.title}}</span></div><p>{{t.question}}</p><small v-if="t.selection" class="guided-message-attachment"><work-icon name="code"/>附带当前版本代码选区</small><small v-if="t.simulation_id" class="guided-message-attachment"><work-icon name="terminal"/>引用模拟记录 #{{t.simulation_id}}</small></article>
                <article class="guided-message"><div class="guided-message-author"><span class="guided-tutor-icon"><work-icon name="spark"/></span>学习导师<span class="guided-action-tag">{{labelAction(t.reply?.action)}}</span></div><div class="guided-rich-text" v-html="renderText(t.reply?.content || '本轮回答已保存，等待处理完成。')"></div>
                  <reply-metrics :metrics="t.metrics"></reply-metrics>
                  <button v-if="t.reply?.file" class="guided-file-link" @click="locate(t.reply.file,t.reply.line)"><work-icon name="file"/>{{t.reply.file}} · 第 {{t.reply.line}} 行<work-icon name="arrow"/></button>
                  <div v-if="t.reply?.workspace_actions?.length" class="guided-workspace-actions"><button v-for="a in t.reply.workspace_actions" :key="a.id" :disabled="busy || !!pendingRequest" @click="perform(()=>executeWorkspaceAction(a))"><work-icon :name="a.kind==='review_task'?'check':a.kind==='create_file'?'plus':'file'"/>{{a.label}}</button></div>
                  <details v-if="t.review_id" class="guided-review-report"><summary>检查依据 · 工作区 v{{t.workspace_version}}<span v-if="!state.reviews?.find(r=>r.id===t.review_id)?.current" class="guided-stale"> · 历史版本，需复核</span></summary><div v-for="(f,i) in state.reviews?.find(r=>r.id===t.review_id)?.findings || []" :key="i"><strong>{{f.status==='passed'?'已满足':f.status==='uncertain'?'待确认':'需处理'}}{{f.requirement?' · 要求 '+f.requirement:''}}</strong><p>{{f.reason}}</p><button v-if="f.path" :disabled="!state.reviews?.find(r=>r.id===t.review_id)?.current" @click="locate(f.path,f.line || 1)">定位 {{f.path}} · {{f.line || 1}}</button></div></details>
                  <div class="guided-message-meta"><button v-if="t.reply?.citations?.length" @click="showSources(t.reply.citations)"><work-icon name="book"/>来源 {{t.reply.citations.length}}</button><button v-for="(c,i) in t.changes" :key="i" class="guided-change" @click="showScore"><work-icon name="chart"/>{{c.section}} {{c.before}} → {{c.after}}<work-icon name="down"/></button></div>
                  <p v-if="t.unlocked" class="guided-unlocked"><work-icon name="check"/>本节已完成，后续小节按先修条件自动解锁。</p>
                  <button v-if="t.status!=='done' && t.committed_version===state.version" class="guided-retry" :disabled="busy" @click="perform(()=>send(t))"><work-icon name="refresh"/>重试本轮评估</button>
                </article>
              </template>
              <article v-if="transientBranch" class="guided-message" role="status">
                <div class="guided-message-author">临时分支答疑 · 不计入对话历史</div>
                <p>{{transientBranch.question}}</p>
                <div class="guided-rich-text" v-html="renderText(transientBranch.content)"></div>
                <p class="guided-muted">已回到：{{transientBranch.resume}}<span v-if="transientBranch.profile_updated"> · 已按你的独立表达更新画像</span></p>
              </article>
            </template>
            <thinking-indicator v-if="sending"></thinking-indicator>
            <thinking-indicator v-else-if="busy" :label="creating || !ready ? '正在准备课程资料…' : '正在保存或处理…'"></thinking-indicator>
          </div>
        </div>
        <button v-if="!followLatest" class="guided-back-latest" @click="scrollEnd">回到最新消息<work-icon name="down"/></button>
        <form v-if="ready && !legacyMode" class="guided-composer" @submit.prevent="perform(()=>send())"><div class="guided-input-shell">
          <div v-if="attached" class="guided-attached"><work-icon name="terminal"/>已引用模拟记录 #{{attached}}<button type="button" class="guided-icon" aria-label="移除模拟结果引用" @click="attached=null"><work-icon name="close"/></button></div>
          <div v-if="selectionAttachment" class="guided-attached"><work-icon name="code"/>已引用 {{selectionAttachment.path}} 的代码选区<button type="button" class="guided-icon" aria-label="移除代码选区引用" @click="selectionAttachment=null;persistDraft()"><work-icon name="close"/></button></div>
          <div v-if="pendingRequest && !sending" class="guided-pending">上次请求尚未确认<button type="button" :disabled="busy" @click="perform(resend)">继续重试</button><button type="button" :disabled="busy" @click="cancelPending">核对后重新输入</button></div>
          <label class="guided-sr-only" for="guided-input">你的理解、问题或代码修改说明</label><textarea id="guided-input" ref="input" v-model="input" maxlength="8000" rows="2" :disabled="busy || !!pendingRequest" @input="persistDraft" placeholder="说说你的理解，或告诉导师你遇到了什么问题…" @keydown.enter="if(!$event.shiftKey && !$event.isComposing){$event.preventDefault();perform(()=>send())}"></textarea>
          <footer><span>Enter 发送 · Shift + Enter 换行</span><button class="guided-send" aria-label="发送" :disabled="busy || !input.trim() || !!pendingRequest"><work-icon name="send"/></button></footer></div><div class="guided-composer-note"><span>按照自己的节奏，想清楚比答得快更重要。</span><span>引导式学习</span></div>
        </form>
      </main>
      <div class="guided-resizer" role="separator" aria-label="调整对话与代码宽度" aria-orientation="vertical" tabindex="0" :aria-valuenow="Math.round(split)" aria-valuemin="35" aria-valuemax="65" @pointerdown="startResize" @pointermove="resize" @pointerup="dragging=false" @pointercancel="dragging=false" @lostpointercapture="dragging=false" @keydown.left.prevent="split=Math.max(35,split-2)" @keydown.right.prevent="split=Math.min(65,split+2)"></div>
      <aside class="guided-code-panel" :class="{'tree-hidden':treeHidden}">
        <header class="guided-code-head"><div class="guided-code-title"><button class="guided-icon" @click="treeHidden=!treeHidden" aria-label="收起或展开文件列表" :aria-expanded="!treeHidden"><work-icon name="panel"/></button><h2>项目代码</h2></div><div class="guided-code-actions"><span class="guided-save-state guided-muted" :class="{'is-dirty':dirty}"><i></i>{{dirty?'未保存':'已保存'}}</span><button :disabled="busy || !dirty" class="guided-save" @click="perform(saveFromToolbar)">保存全部</button><button v-if="activeTask" class="guided-check-task" :disabled="busy || !!pendingRequest" @click="perform(()=>checkWork())" title="保存完整项目并检查当前任务">检查任务</button><button class="guided-primary" :disabled="busy || !state?.files.length || legacyMode" @click="perform(simulate)"><work-icon name="play"/>模拟运行</button><div class="guided-more-anchor"><button class="guided-icon" aria-label="更多文件操作" :aria-expanded="moreOpen" @click="moreOpen=!moreOpen"><work-icon name="more"/></button><div v-if="moreOpen" class="guided-more-menu"><button :disabled="busy || !state || legacyMode" @click="openDialog('fileDialog')">新建 Python 文件</button><button :disabled="busy || !file" @click="perform(attachSelection)">讨论选中代码</button><button :disabled="busy || !state?.blueprint || !!pendingRequest" @click="moreOpen=false;perform(()=>checkWork(null,true))">检查整个项目</button><button :disabled="busy || !file" @click="moreOpen=false;perform(rename)">重命名</button><button :disabled="!file" @click="moreOpen=false;perform(copyCode)">复制代码</button><button :disabled="!file" @click="moreOpen=false;download()">下载当前文件</button><button class="guided-danger" :disabled="busy || !file" @click="moreOpen=false;perform(remove)">删除文件</button></div></div></div></header>
        <div v-if="reviewReturn" class="guided-review-return"><work-icon name="chat"/><span>导师已根据提交代码返回检查反馈。</span><button @click="pane='dialogue';view='split';reviewReturn=false;scrollEnd()">查看导师反馈<work-icon name="arrow"/></button></div>
        <div v-if="state && !legacyMode" class="guided-project">
          <details v-if="fileConflict" class="guided-conflict"><summary>文件版本冲突 · 展开核对服务器内容</summary><pre>{{file.content}}</pre><button :disabled="busy" @click="perform(resolveConflict)">核对后确认保存本地草稿</button></details>
          <details v-if="orphanDrafts.length" class="guided-conflict"><summary>恢复已删除文件的本地草稿</summary><div v-for="[id,draft] in orphanDrafts" :key="id"><label>原文件 #{{id}} 的草稿（复制后可新建文件）</label><textarea :value="draft.content" readonly rows="5"></textarea></div></details>
          <div class="guided-editor-layout"><nav class="guided-files" aria-label="Python 文件列表"><div class="guided-files-head"><span>文件</span><button class="guided-icon" :disabled="busy" @click="openDialog('fileDialog')" aria-label="新建 Python 文件" title="新建 Python 文件"><work-icon name="plus"/></button></div><p class="guided-folder-name">Python 项目</p><button v-for="f in state.files" :key="f.id" :class="{'is-selected':selectedFile===f.id}" :aria-label="f.path+(fileDirty(f)?' *':'')" @click="selectFile(f.id)"><span class="guided-py-icon" aria-hidden="true">py</span><span>{{f.path}}</span><span v-if="fileDirty(f)" class="guided-dirty-dot" aria-label="未保存">*</span></button><p v-if="!state.files.length" class="guided-files-empty">新建 .py 文件开始编写</p></nav>
            <div class="guided-editor-pane"><nav class="guided-editor-tabs" aria-label="打开的 Python 文件"><button v-for="f in state.files" :key="f.id" :class="{'is-selected':selectedFile===f.id}" :aria-pressed="selectedFile===f.id" @click="selectFile(f.id)">{{f.path}}<span v-if="fileDirty(f)" class="guided-tab-dot" aria-label="未保存"></span></button></nav>
              <div v-if="file" class="guided-editor-container"><pre ref="numbers" class="guided-line-numbers" aria-hidden="true">{{lineNumbers}}</pre><div class="guided-code-stack"><pre ref="highlight" class="guided-highlight" aria-hidden="true"><code :style="editorStyle" v-html="highlighted"></code></pre><textarea ref="editor" class="guided-editor" :value="code" :readonly="busy" @input="edit" @scroll="syncEditor" @click="updateCursor" @keyup="updateCursor" @select="updateCursor" @keydown.tab="indent" :aria-label="'编辑 Python 文件 '+file.path" spellcheck="false" autocorrect="off" autocapitalize="off" wrap="off"></textarea></div></div>
              <div v-else class="guided-editor-empty"><work-icon name="code"/><p>从一个 Python 文件开始</p><small>导师会在对话中引导你逐步完善项目。</small><button :disabled="busy" @click="openDialog('fileDialog')"><work-icon name="plus"/>新建文件</button></div>
              <footer v-if="file" class="guided-editor-status"><span>行 {{cursor.line}}，列 {{cursor.column}}</span><span>{{file.path}} · v{{file.revision}} · UTF-8 · Python</span></footer>
            </div>
          </div>
          <section class="guided-simulator" :class="{'is-open':simulationOpen}" aria-label="模拟运行区域"><header><div><work-icon name="terminal"/><h3>模拟结果</h3><span :class="{'guided-stale':simulationStale}">{{simulationStale?'历史版本，请重新模拟':simulation?{output:'预计输出',error:'预计错误',uncertain:'无法确定'}[simulation.prediction.status]:'尚未模拟'}} · 未执行代码</span></div><button class="guided-icon" :aria-expanded="simulationOpen" aria-controls="guided-simulation-body" :aria-label="simulationOpen?'收起模拟结果':'展开模拟结果'" @click="simulationOpen=!simulationOpen"><work-icon name="down"/></button></header>
            <div id="guided-simulation-body" v-show="simulationOpen" class="guided-simulation-body"><div class="guided-run-options"><label for="python-entry">入口文件</label><select id="python-entry" v-model="entry" :disabled="busy"><option value="" disabled>选择入口</option><option v-for="f in state.files" :key="f.id" :value="f.path">{{f.path}}</option></select><button class="guided-text-button" :aria-expanded="optionsOpen" @click="optionsOpen=!optionsOpen">运行选项<work-icon name="down"/></button></div><div v-show="optionsOpen"><label for="simulation-input" class="guided-muted">输入与环境条件（选填）</label><textarea id="simulation-input" v-model="simulationInput" rows="2" maxlength="5000" placeholder="输入参数、已有依赖或数据形状"></textarea></div>
              <div v-if="simulation" class="guided-simulation-result"><strong>{{{output:'预计输出',error:'预计错误',uncertain:'无法确定'}[simulation.prediction.status]}}</strong><pre>{{simulation.prediction.result}}</pre><p>{{simulation.prediction.explanation}}</p><details><summary>假设与版本详情</summary><p>{{simulation.prediction.assumptions}}</p><small>{{simulation.entry}} · 工作区 v{{simulation.workspace_version}} · 快照 #{{simulation.snapshot_id}}</small></details><div class="guided-simulation-footer"><button v-if="simulation.prediction.file" :disabled="simulationStale" @click="locate(simulation.prediction.file,simulation.prediction.line)"><work-icon name="file"/>定位 {{simulation.prediction.file}} : {{simulation.prediction.line}}</button><button :disabled="busy || simulationStale || !ready" @click="attachSimulation"><work-icon name="chat"/>将结果带入对话<work-icon name="arrow"/></button></div></div>
              <p v-else class="guided-muted">选择入口，点击上方“模拟运行”查看预计输出或错误。</p><p class="guided-simulation-help">模拟只提供静态推演；真实训练效果需实际验证。</p>
            </div>
          </section>
        </div>
        <div v-else class="guided-editor-empty"><work-icon name="code"/><p>让想法在代码中成形</p><small>选择项目学习对话后，在这里编辑完整 Python 文件。</small></div>
      </aside>
    </div>
    <dialog ref="deleteSectionDialog" class="guided-modal guided-delete-modal" aria-labelledby="guided-delete-title" @close="deleteSection=null"><form @submit.prevent="perform(deleteSectionHistory)"><h2 id="guided-delete-title">删除本节对话记录？</h2><p>将删除“{{deleteSection?.title}}”中已保存的提问和回复，删除后无法恢复。</p><p class="guided-muted">本操作只清理对话记录；学习路径、完成进度、用于掌握度评价的已核验学习证据和代码文件继续保留。</p><p v-if="error" class="guided-modal-error" role="alert">{{error}}</p><footer><button type="button" :disabled="busy" @click="$refs.deleteSectionDialog.close()">取消</button><button class="guided-delete-confirm" :disabled="busy">{{busy?'正在删除…':'确认删除对话记录'}}</button></footer></form></dialog>
    <teleport to="#workspace-layout-controls"><nav class="guided-view-switch" aria-label="布局模式"><button v-for="(label,key) in {split:'并排视图',dialogue:'专注对话',code:'专注代码'}" :key="key" :aria-label="label" :title="label" :aria-pressed="view===key" @click="setView(key)"><work-icon :name="key==='split'?'panel':key==='code'?'code':'chat'"/></button></nav></teleport>
    <dialog ref="projectDialog" class="guided-modal guided-project-modal"><header><div><span class="guided-eyebrow">完成知识学习，也完成完整项目代码</span><h2>项目要求与实现任务</h2></div><button class="guided-icon" aria-label="关闭项目要求" @click="$refs.projectDialog.close()"><work-icon name="close"/></button></header><template v-if="state?.blueprint"><p>{{state.blueprint.deliverable}}</p><div class="guided-project-outcomes"><span>代码实现：{{state.project_status.code_complete?'完整项目检查通过':'待完成 / 待集成检查'}}</span><span>知识掌握：{{state.project_status.knowledge_complete?'小节已完成':'学习中'}}</span><span>真实运行：待验证</span></div><article v-for="task in state.tasks" :key="task.id" class="guided-project-task"><header><strong>{{task.title}}</strong><small>{{taskLabel(task.status)}}</small></header><p>{{task.objective}}</p><small>建议文件：{{task.current_path}} {{task.symbol?' · '+task.symbol:''}}</small><ol><li v-for="(r,i) in task.requirements" :key="i">{{r}}</li></ol><p class="guided-muted">理解验证：{{task.explanation}}</p><div class="guided-workspace-actions"><button :disabled="busy || !task.prerequisite_met || state.sections.find(s=>s.id===task.section_id)?.status==='locked'" @click="perform(()=>chooseTask(task))">进入此任务</button><button :disabled="busy || !!pendingRequest || !task.prerequisite_met || state.sections.find(s=>s.id===task.section_id)?.status==='locked'" @click="$refs.projectDialog.close();perform(()=>checkWork(task.id))">提交检查</button></div></article><p class="guided-muted">文件名和符号允许等价实现；检查依据是实际代码。代码评审不代表真实训练达标。</p><p v-if="error" class="guided-modal-error">{{error}}</p><footer><button :disabled="busy || !!pendingRequest" class="guided-primary" @click="$refs.projectDialog.close();perform(()=>checkWork(null,true))">检查整个项目</button></footer></template></dialog>
    <dialog ref="fileDialog" class="guided-modal guided-file-modal"><form @submit.prevent="perform(newFile)"><h2>新建 Python 文件</h2><p>在项目中逐步补齐你的实现。</p><label for="python-name">Python 相对路径</label><input id="python-name" v-model="fileName" required placeholder="model.py 或 utils/data.py" maxlength="180"><p v-if="error" class="guided-modal-error" role="alert">{{error}}</p><footer><button type="button" @click="$refs.fileDialog.close()">取消</button><button class="guided-primary" :disabled="busy || !fileName.trim()">创建</button></footer></form></dialog>
    <dialog ref="scoreDialog" class="guided-modal guided-score-modal"><header><div><span class="guided-eyebrow">理解的每一步都有依据</span><h2>本节掌握度</h2></div><button class="guided-icon" @click="$refs.scoreDialog.close()" aria-label="关闭掌握度详情"><work-icon name="close"/></button></header><template v-if="active"><p>{{active.title}} · 能力覆盖 {{active.coverage}}%</p><div v-for="a in active.abilities" :key="a.concept_id+a.dimension" class="guided-ability"><div>{{labels[a.concept_id]}}<small>{{a.label}}</small></div><strong>{{a.score ?? '待验证'}}</strong></div><p class="guided-muted">综合分至少75、各能力至少60、覆盖核心能力、完成关键验证，并有至少两次独立事件后解锁。</p><div class="guided-requirements"><span v-for="(label,key) in {coverage:'能力覆盖',score:'综合分',minimum:'各项最低分',verification:'关键验证',independent_events:'独立证据',code_explained:'代码与解释',project_tasks:'必需代码任务'}" :key="key" :class="{'is-met':active.requirements[key]}"><work-icon :name="active.requirements[key]?'check':'lock'"/>{{label}}</span></div><details class="guided-evidence"><summary>查看最近学习证据</summary><div v-for="e in state.evidence.filter(e=>e.section_id===active.id).slice(-12)" :key="e.id"><strong>{{labels[e.concept_id]}} · {{e.score}}</strong><p>{{e.reason}}</p><blockquote>{{e.quote}}</blockquote></div></details></template><details v-if="state?.priors.length" class="guided-evidence"><summary>相关历史画像 · {{state.priors.length}} 项（本项目仍需验证）</summary><div v-for="(p,i) in state.priors" :key="i"><strong>{{p.concept}} · {{p.source_course}}</strong><p>{{p.quote}}</p><small>来源事件 {{p.source_event_id}} · {{p.reason}} · 历史分 {{p.prior_score}}</small></div></details><footer><button class="guided-primary" @click="$refs.scoreDialog.close()">继续学习</button></footer></dialog>
    <dialog ref="sourceDialog" class="guided-modal guided-source-modal"><header><h2>资料依据</h2><button class="guided-icon" aria-label="关闭资料依据" @click="$refs.sourceDialog.close()"><work-icon name="close"/></button></header><article v-for="(ref,i) in selectedSources" :key="i"><h3>[{{ref.citation_index ?? i+1}}] {{ref.document}}</h3><small>{{ref.section}}</small><blockquote>{{ref.snippet}}</blockquote></article><footer><button class="guided-primary" @click="$refs.sourceDialog.close()">返回对话</button></footer></dialog>
    <dialog ref="historyDialog" class="guided-modal"><header><h2>历史学习记录</h2><button class="guided-icon" aria-label="关闭历史记录" @click="$refs.historyDialog.close()"><work-icon name="close"/></button></header><p v-if="!sessions.some(s=>!s.guided)" class="guided-muted">当前课程暂无旧版会话，项目对话可通过左侧项目切换器访问。</p><button v-for="s in sessions.filter(s=>!s.guided)" :key="s.id" class="guided-history-item" :disabled="busy" @click="$refs.historyDialog.close();perform(()=>choose(s.id))">{{s.title}}<span>只读记录<work-icon name="arrow"/></span></button></dialog>
    <dialog v-if="creating" ref="createDialog" class="guided-modal guided-create" @cancel="creating=false" @close="creating=false"><form @submit.prevent="perform(create)"><h2>开始一个学习项目</h2><p>一个清晰的目标，就是学习的起点。</p><label for="guided-title">对话名称</label><input id="guided-title" v-model="title" required maxlength="100" placeholder="手写数字识别项目"><label for="guided-goal">项目学习目标</label><textarea id="guided-goal" v-model="goal" required maxlength="1200" rows="3" placeholder="描述你希望实现的功能，或想理解的知识。"></textarea><details class="guided-docs-selection"><summary>已选 {{selectedDocs.length}} 份课程资料 · 修改</summary><fieldset><legend class="guided-sr-only">课程资料</legend><label v-for="d in documents" :key="d.id"><input type="checkbox" v-model="selectedDocs" :value="d.id"><span>{{d.name}}<small>{{d.graph_status==='ready'?'图谱已就绪':'创建后尝试生成图谱'}}</small></span></label></fieldset></details><p v-if="!documents.length">还没有课程资料。<button type="button" @click="closeCreate();$emit('documents')">导入资料</button></p><p class="guided-muted">将根据资料和你的相关学习记录安排引导，创建独立的文件与进度。</p><p v-if="error" class="guided-modal-error" role="alert">{{error}}</p><footer><button type="button" :disabled="busy" @click="closeCreate">取消</button><button class="guided-primary" :disabled="busy || !selectedDocs.length || !goal.trim() || !title.trim()">{{busy?'正在准备…':'创建并开始学习'}}</button></footer></form></dialog>
  </section>`,
};
