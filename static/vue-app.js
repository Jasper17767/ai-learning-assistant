import {createApp} from './vue.runtime.js';
import {CardDialogue} from './card-dialogue.js';
import {GuidedWorkspace} from './guided-workspace.js';
import {ModelSettings} from './model-ui.js';
import {KnowledgeGraph} from './knowledge-graph.js';

const graphStatuses = {
  pending: '待生成', generating: '正在生成', ready: '已生成课程图谱',
  failed: '生成失败，可重试', unavailable: '等待配置模型',
};

createApp({
  components: {CardDialogue, GuidedWorkspace, KnowledgeGraph, ModelSettings},
  data: () => ({
    token: sessionStorage.getItem('learningToken'),
    modelSettingsOpen: false,
    username: '', password: '',
    courses: [], cid: 0, sid: 0, sessions: [], docs: [], messages: [], goals: [], profile: null, blocks: [],
    workspaceTitle: '',
    learningConcept: '',
    activeBlockId: '', checkpointDrafts: {}, checkpointReflection: '',
    dialoguePageKey: 'reading', deckSessionVersion: 0, noteReturnPage: null,
    practiceDraft: {code: '', inputs: ''}, practicePlanRequest: 0, practicePlanLoading: false, practicePlanError: '',
    blockReading: [], blockReadingLoading: false, blockReadingError: '', blockReadingRequest: 0,
    blockHelpTurns: [],
    assistantDraft: '', assistantQuote: null,
    unitsOpen: true, sessionsOpen: true,
    feedbackHistory: [], feedbackLoading: false, feedbackError: '', feedbackRequest: 0,
    guidanceRequest: 0, guidanceLoading: false, guidanceError: '',
    cardSending: false,
    blockHelpLoading: false, blockHelpError: '', blockHelpRequest: 0,
    material: null, generatingMaterial: false,
    researchGoal: '', researchJob: null, researchPoll: null, researchElapsed: 0,
    building: false, draftGoal: '', answers: {}, setupStep: 1,
    questions: [
      ['python','你目前用 Python 能做到哪一步？',['初次接触','能读写函数','能独立编程']],
      ['vision','你做过图像相关的项目吗？',['刚开始','处理过图像','训练过模型']],
      ['pixels','灰度图里，一个像素值通常表示什么？',['整张图的类别','每个位置的亮度','还不确定']],
      ['validation','怎样检查模型能否处理新的图片？',['用没参与训练的样本','只看训练成绩','还不确定']],
      ['style','遇到新概念时，你希望怎样开始？',['先看例子','先理解原理','先动手尝试']]
    ],
    page: 'studio', error: '', busy: false,
    studioPanel: 'dialogue', studioPanels: {index: '索引', dialogue: '对话', assistant: '助教'},
    topic: '',
    cards: [], cardForm: null, codeDrafts: {}, cardAnswers: {},
    output: null,
    navOpen: false, sourcesOpen: false, sourceItems: null, sourceIndex: -1,
    docsOpen: false, docsLoading: false, docsError: '', toast: '',
    cardLabels: {explain: '资料讲解', compare: '概念对比', summarize: '章节总结',
      plan: '学习计划', practice: '练习', code: '代码编辑', note: '学习笔记'},
    scaffoldClusters: [
      { id: 'familiar', label: '熟悉 · 结构表达', cards: [
        { name: '简化', frame: '简而言之，我认为____。', desc: '提炼核心观点，快速切入主题', cluster: 'familiar' },
        { name: '分类', frame: '可以从以下几点看：1) ____；2) ____。', desc: '分条梳理多个维度', cluster: 'familiar' },
        { name: '举例', frame: '例如，____。这说明____。', desc: '用具体实例支撑抽象概念', cluster: 'familiar' },
        { name: '类比', frame: '这就像____，有助于解释____。', desc: '借助熟悉事物理解新概念', cluster: 'familiar' },
      ] },
      { id: 'semi', label: '半熟悉 · 构建推理', cards: [
        { name: '归因', frame: '我认为____是因为____，这会导致____。', desc: '梳理因果链条，强化逻辑', cluster: 'semi' },
        { name: '辨析', frame: '一方面，____；另一方面，____。', desc: '对比权衡不同机制或条件', cluster: 'semi' },
        { name: '组织', frame: '起初我以为____，后来发现____，所以现在认为____。', desc: '呈现认知修正过程', cluster: 'semi' },
        { name: '反驳', frame: '然而，一个反例是____，所以____。', desc: '检验边界条件与反例', cluster: 'semi' },
      ] },
      { id: 'unfamiliar', label: '陌生 · 激活思考', cards: [
        { name: '推测', frame: '也许____，但我不确定____。', desc: '大胆提出初步猜想，不必怕错', cluster: 'unfamiliar' },
        { name: '假设', frame: '如果____，那么____，这表明____。', desc: '通过条件推演探索规律', cluster: 'unfamiliar' },
        { name: '质疑', frame: '这是否意味着____？如果是，____。', desc: '主动发问以澄清边界', cluster: 'unfamiliar' },
        { name: '追问', frame: '关于____，你能提示我下一步该看哪部分吗？', desc: '聚焦卡点寻求渐进提示', cluster: 'unfamiliar' },
      ] },
    ],
  }),
  computed: {
    dialogueScope() { return this.cid + ':' + (this.activeBlockId || 'free') + ':' + this.deckSessionVersion; },
    dialoguePages() {
      const pages = this.activeBlock
        ? [{key: 'reading', kind: 'reading', title: '课程资料'},
          ...(this.activeBlock.learning_cards || []).map(card => ({
            key: 'guide:' + card.id, kind: 'guide', title: card.title, item: card,
          })),
          {key: 'checkpoint', kind: 'checkpoint', title: '检查点与反馈'}]
        : [{key: 'free', kind: 'free', title: '自由对话'}];
      for (const card of this.studioTimeline) pages.push({
        key: 'stored:' + card.id, kind: 'stored',
        title: card.topic || card.type || this.cardLabels[card.kind] || '学习卡片', item: card,
      });
      if (this.cardForm) pages.push({key: 'note-draft', kind: 'note', title: '新建学习笔记'});
      return pages;
    },
    dialoguePageIndex() {
      return Math.max(0, this.dialoguePages.findIndex(slide => slide.key === this.dialoguePageKey));
    },
    activeBlock() {
      return this.blocks.find(block => block.id === this.activeBlockId);
    },
    currentBlock() {
      return this.blocks.find(block => block.status === 'current');
    },
    messagesInScope() {
      const blockId = this.activeBlock?.id || null;
      return this.messages.filter(message => (message.block_id || null) === blockId);
    },
    studioTimeline() {
      const active = this.activeBlock?.id || null;
      return [
        ...this.messagesInScope.filter(message => !message.studio_card_id && this.activeBlock).map(message => ({...message, kind: 'message'})),
        ...this.cards.filter(card => card.block_id === active),
      ].sort((a, b) => a.id - b.id);
    },
    cardFrames() { return this.scaffoldClusters.flatMap(group => group.cards); },
    freeTurns() { return this.messagesInScope.filter(turn => !turn.studio_card_id); },
    assistantTurns() { return this.activeBlock ? this.blockHelpTurns : this.messagesInScope; },
    readingFocus() {
      const evidence = this.activeBlock?.question?.evidence;
      if (!evidence) return 0;
      const index = this.blockReading.findIndex(section => section.document_id === evidence.document_id &&
        section.first_chunk <= evidence.chunk && evidence.chunk <= section.last_chunk);
      return Math.max(index, 0);
    },
    hasCheckpointAnswer() {
      return this.activeBlock?.questions?.some(question => question.last_attempt) || false;
    },
    practicePassed() {
      return this.activeBlock?.practice_progress?.assessment?.status === 'passed';
    },
    practiceEdited() {
      const block = this.activeBlock;
      if (!block?.practice) return false;
      return this.practiceDraft.code !== (block.practice_progress?.code ?? block.practice.starter_code) ||
        this.practiceDraft.inputs !== (block.practice_progress?.inputs ?? '');
    },
    checkpointProgress() {
      const questions = this.activeBlock?.questions?.filter(question => !question.related_to) || [];
      return {passed: questions.filter(question => question.last_attempt?.assessment?.status === 'passed').length + Number(this.practicePassed),
        total: questions.length + Number(Boolean(this.activeBlock?.practice))};
    },
    activeSources() {
      if (this.sourceItems) return this.sourceItems;
      if (this.page === 'studio') {
        return this.activeBlock?.citations || this.messagesInScope.at(-1)?.citations || [];
      }
      return (this.output && this.output.citations) || [];
    },
  },
  watch: {
    dialoguePages(pages, previous) {
      if (pages.some(page => page.key === this.dialoguePageKey)) return;
      const index = Math.max(0, previous.findIndex(page => page.key === this.dialoguePageKey));
      this.dialoguePageKey = pages[Math.min(index, pages.length - 1)].key;
    },
  },
  methods: {
    goToDialoguePage(key) {
      if (!this.dialoguePages.some(page => page.key === key)) return;
      this.dialoguePageKey = key;
      this.sourcesOpen = false;
      this.studioPanel = 'dialogue';
    },
    turnDialoguePage(offset) {
      const index = this.dialoguePageIndex + offset;
      if (index >= 0 && index < this.dialoguePages.length) this.goToDialoguePage(this.dialoguePages[index].key);
    },
    navBtnClass(id) {
      return id === this.page
        ? 'w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-xs font-medium bg-[#F3F4F6] text-[#111827] transition-colors'
        : 'w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-xs text-[#4B5563] hover:bg-[#F9FAFB] hover:text-[#111827] transition-colors';
    },
    showToast(msg) {
      this.toast = msg;
      clearTimeout(this._toast);
      this._toast = setTimeout(() => { this.toast = ''; }, 2200);
    },
    formatText(text) {
      return String(text || '')
        .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
        .replace(/\*\*(.+?)\*\*/g, '<strong class="font-semibold text-[#111827]">$1</strong>')
        .replace(/\n/g, '<br>')
        .replace(/\[(\d+)\]/g, (_, n) => `<button type="button" data-cite="${n}" class="cite-chip" title="查看来源 [${n}]">${n}</button>`);
    },
    onBodyClick(e, m) {
      const chip = e.target.closest('.cite-chip');
      if (chip && m && m.citations && m.citations.length) {
        this.showSources(m.citations, Number(chip.dataset.cite) - 1);
      }
    },
    showSources(items, index) {
      this.sourceItems = items;
      this.sourceIndex = index;
      this.sourcesOpen = true;
      this.navOpen = false;
      if (this.page === 'studio') {
        this.studioPanel = 'dialogue';
        this.$nextTick(() => this.$refs.studioSources?.focus({preventScroll: true}));
      }
    },
    quoteBlockSource(index) {
      const ref = this.activeBlock.citations[index];
      this.setAssistantQuote({card: 'reading', source_index: index, title: ref.section,
        content: ref.snippet, document: ref.document});
    },
    setAssistantQuote(quote) {
      this.assistantQuote = quote;
      this.studioPanel = 'assistant';
      this.$nextTick(() => this.$refs.assistantInput?.focus());
    },
    async quoteStoredCard(card) {
      if (card.kind === 'code' && this.codeIsEdited(card)) await this.reviseCode(card, false);
      this.setAssistantQuote({
        card: 'stored:' + card.id, stored_id: card.id, title: card.topic,
        content: card.kind === 'code' ? card.code : card.exercise?.stem || card.content || '',
        code_card_id: card.kind === 'code' && card.code.trim() ? card.id : undefined,
        prediction: card.analysis?.result,
      });
    },
    async quotePractice() {
      if (this.practiceDraft.code.trim() && (this.practiceEdited || !this.activeBlock.practice_progress)) {
        await this.revisePractice('save');
      }
      this.setAssistantQuote({card: 'practice', title: this.activeBlock.practice.skill,
        content: this.activeBlock.practice_progress?.code || this.activeBlock.practice.prompt,
        practice_revision: this.activeBlock.practice_progress?.code.trim()
          ? this.activeBlock.practice_progress.revision : undefined,
        prediction: this.activeBlock.practice_progress?.analysis?.result});
    },
    quoteQuestion(question) {
      this.setAssistantQuote({card: 'question:' + question.discussion_id, title: question.topic || '检查点',
        content: question.prompt});
    },
    async sendAssistant() {
      const text = this.assistantDraft.trim();
      if (!text || this.cardSending) return;
      const quote = this.assistantQuote, block = this.activeBlockId, session = this.sid;
      if (this.activeBlock) {
        const {source_index, code_card_id, practice_revision} = quote || {};
        await this.sendBlockCard(quote?.card || null, text, '', {source_index, code_card_id, practice_revision});
      } else {
        await this.sendFreeCard(text, '', quote?.stored_id || null);
      }
      if (block === this.activeBlockId && (block || !session || session === this.sid)) {
        this.assistantDraft = '';
        this.assistantQuote = null;
      }
    },
    cancelAssistantQuote() {
      this.assistantQuote = null;
    },
    async api(path, method = 'GET', data) {
      const form = data instanceof FormData, auth = path.startsWith('/auth/');
      const headers = {
        ...(!auth && this.token ? { Authorization: 'Bearer ' + this.token } : {}),
        ...(data && !form ? { 'Content-Type': 'application/json' } : {}),
      };
      let r;
      try {
        r = await fetch('/api' + path, { method, headers, body: form ? data : data ? JSON.stringify(data) : undefined });
      } catch {
        throw Error('无法连接服务，请确认已启动智学助手');
      }
      const x = await r.json().catch(() => null);
      if (!r.ok) {
        if (r.status === 401 && !auth) { this.logout(); throw Error('登录已过期，请重新登录'); }
        if (r.status === 422 && auth) throw Error('用户名须为 2–50 个字符，密码须为 8–128 个字符');
        throw Error(typeof x?.detail === 'string' ? x.detail : '操作失败（HTTP ' + r.status + '）');
      }
      if (!x) throw Error('服务返回格式异常');
      return x.data;
    },
    async run(fn) {
      if (this.busy) return;
      this.busy = true;
      this.error = '';
      try { await fn(); } catch (e) { this.error = e.message; } finally { this.busy = false; }
    },
    async auth(mode) {
      const username = this.username.trim(), password = this.password;
      if (username.length < 2 || username.length > 50 || password.length < 8 || password.length > 128) throw Error('用户名须为 2–50 个字符，密码须为 8–128 个字符');
      this.token = (await this.api('/auth/' + mode, 'POST', { username, password })).token;
      sessionStorage.setItem('learningToken', this.token);
      this.password = '';
      await this.refresh();
    },
    logout() {
      clearInterval(this.researchPoll); this.researchPoll = null; this.researchJob = null;
      this.draftGoal=''; this.answers={}; this.setupStep=1; this.building=false; this.page='studio';
      sessionStorage.removeItem('learningToken');
      this.token = null;
      this.modelSettingsOpen = false;
      this.sourceItems = null; this.sourcesOpen = false; this.navOpen = false;
      this.cid = 0; this.sid = 0;
      this.courses = []; this.sessions = []; this.docs = []; this.messages = []; this.goals = []; this.profile = null; this.blocks = [];
      this.material = null; this.learningConcept = '';
      this.output = null;
      this.setCards([]);
      this.selectBlock('');
      this.topic = ''; this.error = '';
      this.docsOpen = false; this.docsError = ''; this.toast = '';
    },
    async refresh() {
      this.courses = await this.api('/courses');
      const latest=this.courses.at(-1);
      await this.course(this.cid || (latest?.project_first ? latest.id : 0));
    },
    newProject() {
      clearInterval(this.researchPoll); this.researchPoll=null;
      this.researchJob=null; this.setupStep=1; this.answers={}; this.draftGoal='';
      this.building=false; this.docsOpen=false; this.error=''; this.navOpen=false;
      this.page='studio'; this.cid=0; this.workspaceTitle='';
    },
    async submitProject() {
      const goal=this.draftGoal.trim();
      if (goal.length<4 || !this.questions.every(([k])=>this.answers[k])) throw Error('请补充项目目标和初始问题');
      const job=await this.api('/projects','POST',{goal,intake:this.answers});
      this.cid=job.course_id; this.building=true; this.researchJob=job;
      await this.refresh();
    },
    async course(id) {
      this.building=false;
      if (!id || this.courses.find(c=>c.id===id)?.project_first) this.page='studio';
      clearInterval(this.researchPoll); this.researchPoll = null; this.researchJob = null;
      this.researchGoal = ''; this.researchElapsed = 0;
      this.cid = id; this.workspaceTitle = '';
      this.navOpen = false;
      this.sid = 0; this.output = null; this.messages = []; this.docs = [];
      this.setCards([]);
      this.material = null; this.learningConcept = ''; this.profile = null; this.goals = []; this.blocks = [];
      this.selectBlock('');
      this.sessions = [];
      if (id) {
        const [sessions] = await Promise.all([
          this.api('/courses/' + id + '/sessions'), this.loadDocs().catch(() => {}),
        ]);
        this.sessions = sessions;
      }
      this.sid = this.sessions.at(-1)?.id || 0;
      if (this.sid && this.courses.find(c=>c.id===id)?.project_first) await this.restoreResearch();
      if (this.courses.find(c=>c.id===id)?.project_first && !this.sessions.length) {
        this.building=true;
        await this.restoreResearch();
        if (this.researchJob?.session_id) {
          this.sessions=await this.api('/courses/'+id+'/sessions');
          this.building=false;
        }
      }
      await this.open(this.page);
    },
    async open(p) {
      if (p !== 'studio') this.learningConcept = '';
      this.sourceItems = null; this.sourceIndex = -1; this.sourcesOpen = false;
      this.page = p; this.output = null;
      if (!this.cid) return;
      const base = '/courses/' + this.cid;
      // GuidedWorkspace owns session state, project files and progression.

      if (p === 'path') {
        [this.goals, this.material] = await Promise.all([this.api(base + '/goals'), this.api(base + '/material')]);
      }
      if (p === 'profile') {
        [this.profile, this.material] = await Promise.all([
          this.api('/graphs/profile/' + this.cid), this.api(base + '/material'),
        ]);
      }
    },
    async goto(p) {
      if (p === 'practice') { await this.openFeedback(); return; }
      this.navOpen = false; this.sourcesOpen = false;
      if (!this.cid || this.building) p='studio';
      await this.open(p);
    },
    async create(kind) {
      const content = prompt(kind === 'courses' ? '课程名称' : '会话名称');
      if (!content?.trim()) return;
      const r = await this.api('/' + kind, 'POST', { content, course_id: this.cid });
      if (kind === 'courses') {
        this.cid = r.id;
        await this.refresh();
        await this.openDocsModal();
        this.showToast('课程已创建，请填写学习目标自动搜集资料');
      } else {
        this.sessions.push({ id: r.id, title: content.trim().slice(0, 80) });
        await this.chooseSession(r.id);
      }
    },
    async loadDocs() {
      if (!this.cid) return;
      const docs = await this.api('/courses/' + this.cid + '/documents');
      this.docs = docs.map(doc => ({...doc, statusLabel: graphStatuses[doc.graph_status] || graphStatuses.pending}));
    },
    async startResearch() {
      const goal = this.researchGoal.trim();
      if (goal.length < 8) throw Error('请具体描述学习目标，至少8个字符');
      const courseId = this.cid;
      this.researchJob = await this.api('/courses/' + courseId + '/research', 'POST', {goal});
      this.watchResearch(courseId, this.researchJob.id);
    },
    watchResearch(courseId, jobId) {
      clearInterval(this.researchPoll);
      let polling = false;
      this.researchPoll = setInterval(async () => {
        if (polling || this.cid !== courseId) return;
        polling = true;
        try {
          const job = await this.api('/courses/' + courseId + '/research/' + jobId);
          if (this.cid !== courseId) return;
          this.researchJob = job;
          this.researchElapsed = job.elapsed_seconds;
          if (['ready', 'failed', 'interrupted'].includes(job.status)) {
            clearInterval(this.researchPoll); this.researchPoll = null;
            await this.loadDocs();
            if (job.status === 'ready' && job.session_id) {
              this.docsOpen=false; this.page='studio'; this.building=false;
              await this.course(courseId); return;
            }
            if (job.status === 'ready') {
              if (['path', 'profile', 'studio'].includes(this.page)) await this.open(this.page);
              this.showToast('联网课程已通过验收，可查看图谱并开始学习');
            }
          }
        } catch (error) {
          this.docsError = error.message;
          if (this.building) this.error='进度获取中断，请刷新进度。';
          clearInterval(this.researchPoll); this.researchPoll = null;
        } finally { polling = false; }
      }, 2000);
    },
    async restoreResearch() {
      if (!this.cid) return;
      const courseId = this.cid;
      const jobs = await this.api('/courses/' + courseId + '/research');
      if (this.cid !== courseId || !jobs.length) return;
      this.researchJob = jobs.at(-1);
      this.researchGoal = this.researchJob.goal;
      if (!['ready', 'failed', 'interrupted'].includes(this.researchJob.status)) this.watchResearch(courseId, this.researchJob.id);
    },
    async loadBlocks() {
      this.blocks = await this.api('/courses/' + this.cid + '/blocks');
      this.syncCheckpointDrafts();
      this.selectBlock((this.currentBlock || this.blocks.at(-1))?.id || '');
    },
    async chooseSession(id, restoreScope = false) {
      const [messages, cards] = id ? await Promise.all([
        this.api('/sessions/' + id + '/messages'), this.api('/sessions/' + id + '/cards'),
      ]) : [[], []];
      this.sid = id;
      this.deckSessionVersion++;
      this.cancelAssistantQuote();
      this.messages = messages;
      this.setCards(cards);
      this.cardForm = null;
      this.dialoguePageKey = this.activeBlock ? 'reading' : 'free';
      if (restoreScope && !this.studioTimeline.length) {
        const visibleBlocks = new Set(this.blocks.filter(block => block.status !== 'locked').map(block => block.id));
        const latest = [...messages, ...cards].sort((a, b) => b.id - a.id)
          .find(item => !item.block_id || visibleBlocks.has(item.block_id));
        if (latest) this.selectBlock(latest.block_id || '');
      }
      this.studioPanel = 'dialogue';
    },
    selectBlock(id) {
      this.activeBlockId = id;
      this.dialoguePageKey = id ? 'reading' : 'free';
      this.assistantDraft = '';
      this.cancelAssistantQuote();
      this.loadBlockReading();
      this.cardForm = null;
      this.checkpointDrafts = {};
      this.syncCheckpointDrafts();
      this.resetPracticeDraft();
      this.loadPracticePlan();
      this.loadGuidance();
      this.checkpointReflection = this.activeBlock?.last_attempt?.reflection || '';
      this.blockHelpSource = null;
      this.loadBlockHelp();
      this.loadFeedback();
      this.sourceItems = null; this.sourceIndex = -1; this.sourcesOpen = false;
      this.studioPanel = 'dialogue';
    },
    blockUrl(action) {
      return '/courses/' + this.cid + '/blocks/' + encodeURIComponent(this.activeBlock.id) + '/' + action;
    },
    async loadBlockReading() {
      const request = ++this.blockReadingRequest;
      this.blockReading = [];
      this.blockReadingError = '';
      this.blockReadingLoading = Boolean(this.activeBlock);
      if (!this.activeBlock) return;
      try {
        const sections = await this.api(this.blockUrl('reading'));
        if (request === this.blockReadingRequest) this.blockReading = sections;
      } catch (error) {
        if (request === this.blockReadingRequest) this.blockReadingError = error.message;
      } finally {
        if (request === this.blockReadingRequest) this.blockReadingLoading = false;
      }
    },
    async loadBlockHelp() {
      const request = ++this.blockHelpRequest;
      this.blockHelpTurns = [];
      this.blockHelpError = '';
      this.blockHelpLoading = Boolean(this.activeBlock);
      if (!this.activeBlock) return;
      try {
        const turns = await this.api(this.blockUrl('help'));
        if (request === this.blockHelpRequest) {
          this.blockHelpTurns = turns;
          this.scrollBlockHelp();
        }
      } catch (error) {
        if (request === this.blockHelpRequest) this.blockHelpError = error.message;
      } finally {
        if (request === this.blockHelpRequest) this.blockHelpLoading = false;
      }
    },
    syncCheckpointDrafts() {
      for (const question of this.activeBlock?.questions || []) {
        this.checkpointDrafts[question.id] ??= question.last_attempt?.answer || '';
      }
    },
    resetPracticeDraft() {
      const block = this.activeBlock;
      this.practiceDraft = {code: block?.practice_progress?.code ?? block?.practice?.starter_code ?? '',
        inputs: block?.practice_progress?.inputs || ''};
    },
    async loadPracticePlan() {
      const request = ++this.practicePlanRequest;
      this.practicePlanError = '';
      this.practicePlanLoading = this.activeBlock?.practice_state === 'pending';
      if (!this.practicePlanLoading) return;
      try {
        const blocks = await this.api(this.blockUrl('practice-plan'), 'POST');
        if (request === this.practicePlanRequest) {
          this.blocks = blocks;
          this.syncCheckpointDrafts();
          this.resetPracticeDraft();
        }
      } catch (error) {
        if (request === this.practicePlanRequest) this.practicePlanError = error.message;
      } finally {
        if (request === this.practicePlanRequest) this.practicePlanLoading = false;
      }
    },
    async submitCheckpoint(question) {
      this.blocks = await this.api(this.blockUrl('checkpoint'), 'POST', {
        content: this.checkpointDrafts[question.id].trim(), question_id: question.id,
      });
      this.syncCheckpointDrafts();
      this.loadGuidance();
      this.loadFeedback();
    },
    async revisePractice(action) {
      const block = this.activeBlock;
      this.blocks = await this.api(this.blockUrl('practice-code'), 'PUT', {
        ...this.practiceDraft, task_id: block.practice.id, revision: block.practice_progress?.revision || 0, action,
      });
      this.resetPracticeDraft();
      this.syncCheckpointDrafts();
      if (action === 'submit') this.loadGuidance();
      if (action === 'submit') this.loadFeedback();
    },
    async reviewCheckpoint() {
      this.blocks = await this.api(this.blockUrl('review'), 'POST', {
        attempt_id: this.activeBlock.last_attempt.id, reflection: this.checkpointReflection,
      });
    },
    scrollBlockHelp() {
      this.$nextTick(() => {
        const thread = this.$refs.blockHelpThread;
        if (thread) thread.scrollTop = thread.scrollHeight;
      });
    },
    async loadGuidance() {
      const request = ++this.guidanceRequest;
      const block = this.activeBlock;
      this.guidanceError = '';
      this.guidanceLoading = Boolean(block);
      if (!block) return;
      try {
        const sections = await this.api(this.blockUrl('guidance'), 'POST');
        if (request !== this.guidanceRequest || block.id !== this.activeBlock?.id) return;
        // Practice planning and studio guidance are independent requests; retain the
        // newer practice snapshot if it arrived while the teaching agents ran.
        const current = this.activeBlock;
        this.blocks = sections.map(unit => {
          if (unit.id !== block.id) return unit;
          if (current.practice_state !== 'pending' && unit.practice_state === 'pending' ||
              (current.practice_progress?.revision || 0) > (unit.practice_progress?.revision || 0)) {
            return {...unit, practice_state: current.practice_state, practice: current.practice,
              practice_progress: current.practice_progress};
          }
          return unit;
        });
        this.syncCheckpointDrafts();
      } catch (error) {
        if (request === this.guidanceRequest) this.guidanceError = error.message;
      } finally {
        if (request === this.guidanceRequest) this.guidanceLoading = false;
      }
    },
    turnsFor(key) {
      return this.blockHelpTurns.filter(turn => (turn.card || 'reading') === key);
    },
    async sendBlockCard(key, question, scaffold, attachment = {}) {
      const request = this.blockHelpRequest;
      this.cardSending = true;
      try {
        const turn = await this.api(this.blockUrl('help'), 'POST', {card: key, question, scaffold, ...attachment});
        if (request === this.blockHelpRequest) {
          this.blockHelpTurns.push(turn);
          this.scrollBlockHelp();
        }
      } finally {
        this.cardSending = false;
      }
      if (request === this.blockHelpRequest) this.loadGuidance();
    },
    async sendPracticeCard(question, scaffold) {
      if (this.practiceDraft.code.trim() && (this.practiceEdited || !this.activeBlock.practice_progress)) {
        await this.revisePractice('save');
      }
      const progress = this.activeBlock.practice_progress;
      await this.sendBlockCard('practice', question, scaffold, progress?.code.trim()
        ? {practice_revision: progress.revision} : {});
    },
    async sendStoredCard(card, question, scaffold) {
      if (card.kind === 'code' && this.codeIsEdited(card)) await this.reviseCode(card, false);
      if (this.activeBlock) {
        await this.sendBlockCard('stored:' + card.id, question, scaffold,
          card.kind === 'code' && card.code.trim() ? {code_card_id: card.id} : {});
      } else {
        await this.sendFreeCard(question, scaffold, card.id);
      }
    },
    async sendFreeCard(content, scaffold, cardId = null) {
      const course = this.cid, originalSession = this.sid;
      this.cardSending = true;
      try {
        await this.ensureStudioSession('自由学习对话');
        const turn = await this.api('/sessions/' + this.sid + '/messages', 'POST', {
          content, mode: 'auto', scaffold, studio_card_id: cardId,
        });
        if (this.cid === course && (!originalSession || originalSession === this.sid) && turn.session_id === this.sid) {
          this.messages = this.messages.filter(message => !message.ephemeral);
          this.messages.push(turn);
        }
      } finally {
        this.cardSending = false;
      }
    },
    async openDocsModal() {
      this.navOpen = false;
      this.sourcesOpen = false;
      this.docsOpen = true;
      if (!this.cid) return;
      this.docsError = '';
      this.docsLoading = true;
      try {
        await Promise.all([this.loadDocs(), this.restoreResearch()]);
      } catch (error) {
        if (!this.token) throw error;
        this.docsError = error.message;
      } finally {
        this.docsLoading = false;
      }
    },
    async viewDocumentGraph() {
      this.docsOpen = false;
      await this.goto('profile');
    },
    async upload(e) {
      const input = e.target, file = input.files[0];
      if (!file) return;
      const form = new FormData();
      form.append('file', file);
      input.value = '';
      await this.generateFromMaterial('/courses/' + this.cid + '/documents', form);
    },
    async generateFromMaterial(url, data) {
      this.generatingMaterial = true;
      try {
        const result = await this.api(url, 'POST', data);
        await this.loadDocs();
        if (['path', 'profile', 'studio'].includes(this.page)) await this.open(this.page);
        this.showToast(result.graph_status === 'ready' ? '知识图谱、教案和画像已更新' : '资料已入库 · ' + (graphStatuses[result.graph_status] || graphStatuses.pending));
      } finally {
        this.generatingMaterial = false;
      }
    },
    async refreshGraph() { await this.loadDocs(); await this.open('profile'); },
    lessonConcepts(lesson) {
      const ids = new Set(this.material.plan.edges.filter(edge => edge.type === 'teaches' && edge.from === lesson.id).map(edge => edge.to));
      return this.material.knowledge.nodes.filter(node => ids.has(node.id));
    },
    async deleteDoc(d) {
      if (!confirm('删除资料？')) return;
      await this.api('/courses/' + this.cid + '/documents/' + d.id, 'DELETE');
      await this.loadDocs();
      if (['path', 'profile', 'studio'].includes(this.page)) await this.open(this.page);
      this.showToast('资料已删除');
    },
    async ensureStudioSession(fallback) {
      if (this.sid) return;
      const title = (this.activeBlock?.title || fallback).slice(0, 80);
      const session = await this.api('/sessions', 'POST', { content: title, course_id: this.cid });
      this.sessions.push({ id: session.id, title });
      this.sid = session.id;
    },
    setCards(cards) {
      this.cards = cards;
      this.cardAnswers = {};
      this.codeDrafts = {};
      for (const card of cards) this.initCard(card);
    },
    initCard(card) {
      if (card.kind === 'code') {
        this.codeDrafts[card.id] = {language: card.language, code: card.code, inputs: card.inputs};
      } else if (card.kind === 'practice') {
        this.cardAnswers[card.id] = card.feedback?.answer || '';
      }
    },
    startNote() {
      if (!this.cardForm) this.noteReturnPage = this.dialoguePageKey;
      this.cardForm = {kind: 'note', content: ''};
      this.goToDialoguePage('note-draft');
      this.$nextTick(() => document.getElementById('studio-card-input')?.focus({preventScroll: true}));
    },
    cancelNote() {
      this.cardForm = null;
      this.goToDialoguePage(this.noteReturnPage || (this.activeBlock ? 'reading' : 'free'));
      this.noteReturnPage = null;
    },
    async createCard(form) {
      await this.ensureStudioSession(this.cardLabels[form.kind]);
      const card = await this.api('/sessions/' + this.sid + '/cards', 'POST', {
        ...form, block_id: this.activeBlock?.id || null,
      });
      this.cards.push(card);
      this.initCard(card);
      this.cardForm = null;
      this.goToDialoguePage('stored:' + card.id);
      return card;
    },
    async answerCard(card) {
      card.feedback = await this.api('/exercises/' + card.exercise.id + '/answer', 'POST', {
        content: this.cardAnswers[card.id],
      });
      this.loadFeedback();
      this.loadGuidance();
    },
    async deleteCard(card) {
      if (!confirm('删除这张自建卡片？已提交的作答和学习记录会保留。')) return;
      await this.api('/sessions/' + card.session_id + '/cards/' + card.id, 'DELETE');
      this.cards = this.cards.filter(item => item.id !== card.id);
      delete this.codeDrafts[card.id];
      delete this.cardAnswers[card.id];
      if (this.assistantQuote?.stored_id === card.id) this.cancelAssistantQuote();
    },
    async openFeedback() { await this.goto('studio'); },
    async loadFeedback() {
      const request = ++this.feedbackRequest;
      this.feedbackHistory = [];
      this.feedbackError = '';
      this.feedbackLoading = Boolean(this.activeBlock);
      if (!this.activeBlock) return;
      try {
        const history = await this.api(this.blockUrl('feedback'));
        if (request === this.feedbackRequest) this.feedbackHistory = history;
      } catch (error) {
        if (request === this.feedbackRequest) this.feedbackError = error.message;
      } finally {
        if (request === this.feedbackRequest) this.feedbackLoading = false;
      }
    },
    async addReinforcement() {
      if (!this.activeBlock) return;
      const block = this.activeBlock.id;
      await this.ensureStudioSession('巩固练习');
      const card = await this.api('/sessions/' + this.sid + '/cards/reinforcement', 'POST', {block_id: block});
      this.cards.push(card);
      this.initCard(card);
      this.goToDialoguePage('stored:' + card.id);
    },
    async reviseCode(card, analyze) {
      const revised = await this.api('/sessions/' + this.sid + '/cards/' + card.id + '/code', 'PUT', {
        ...this.codeDrafts[card.id], revision: card.revision, analyze,
      });
      Object.assign(card, revised);
      this.initCard(card);
      this.showToast(analyze ? '模型推演完成' : '代码已保存');
    },
    codeIsEdited(card) {
      const draft = this.codeDrafts[card.id];
      return draft && ['language', 'code', 'inputs'].some(key => draft[key] !== card[key]);
    },
    async goal() {
      await this.api('/goals', 'POST', { course_id: this.cid, content: this.topic });
      await this.open('path');
    },
    async path(g, operation) {
      if (operation === 'preview') { this.output = await this.api('/goals/' + g.id + '/replan', 'POST', {}); return; }
      await this.api('/goals/' + g.id + '/path', 'PUT', {
        confirmed: true,
        done: g.nodes.filter(n => n.checked ?? n.status === 'done').map(n => n.id),
        order: operation === 'apply' ? this.output.order : null,
        version: g.version ?? 1,
        profile_version: operation === 'apply' ? this.output.profile_version : g.profile_version,
        labels: g.nodes.map(n => n.label),
      });
      await this.open('path');
    },
    async goalContent(g, n) {
      this.output = await this.api('/goals/' + g.id + '/nodes/' + n.id + '/content', 'POST', {});
      this.output.goal_id = g.id;
    },
    async learnConcept(id) { this.learningConcept = id; await this.goto('studio'); },
    async goalBlock(node) { await this.learnConcept(node.concept_id); },
  },
  mounted() {
    if (this.token) this.run(() => this.refresh());
  },
  beforeUnmount() { clearInterval(this.researchPoll); },
}).mount('#app');
