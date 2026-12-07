export const ReplyMetrics = {
  props: {metrics: Object},
  computed: {
    duration() { return (this.metrics.duration_ms / 1000).toFixed(2); },
    tokens() {
      if (this.metrics.total_tokens != null) return this.metrics.total_tokens.toLocaleString() + ' Token';
      return this.metrics.known_total_tokens ? '已统计 ' + this.metrics.known_total_tokens.toLocaleString() + ' Token（部分调用未返回用量）' : 'Token 用量未返回';
    },
    detail() {
      return '本轮包含路由、评估及回复的全部模型调用。输入：' + (this.metrics.prompt_tokens ?? '未知') +
        '；输出（含服务商计入的思考 Token）：' + (this.metrics.completion_tokens ?? '未知') + '。耗时从后端开始处理本次请求计起。';
    },
  },
  template: `<div v-if="metrics" class="reply-metrics" :title="detail"><span>{{metrics.model_calls ? metrics.model : '离线回复'}}</span><span>{{tokens}}</span><span>本轮耗时 {{duration}} 秒</span><span v-if="metrics.model_calls > 1">{{metrics.model_calls}} 次模型调用</span></div>`,
};

export const ThinkingIndicator = {
  props: {label: {type: String, default: '老师思考中…'}},
  data: () => ({elapsed: 0, started: 0, timer: null}),
  mounted() {
    this.started = performance.now();
    this.timer = setInterval(() => { this.elapsed = Math.floor((performance.now() - this.started) / 1000); }, 1000);
  },
  beforeUnmount() { clearInterval(this.timer); },
  template: '<div class="thinking-indicator" role="status" aria-live="polite"><span class="thinking-spinner" aria-hidden="true"></span><span>{{label}}</span><small aria-hidden="true">已等待 {{elapsed}} 秒</small><span class="thinking-dots" aria-hidden="true"><i></i><i></i><i></i></span></div>',
};

export const ModelSettings = {
  props: {api: Function},
  emits: ['close'],
  data: () => ({providers: [], provider: 'deepseek', model: '', apiKey: '', loading: true, saving: false, error: '', notice: ''}),
  computed: {
    selected() { return this.providers.find(item => item.id === this.provider); },
  },
  methods: {
    apply(settings) {
      this.providers = settings.providers;
      this.provider = settings.provider;
      this.model = settings.model;
      this.apiKey = '';
    },
    changeProvider() {
      this.model = this.selected.models[0];
      this.apiKey = ''; this.error = ''; this.notice = '';
    },
    async save() {
      if (this.saving || this.loading) return;
      this.error = ''; this.notice = '';
      if (!this.model.trim()) { this.error = '请选择或填写模型名称'; return; }
      if (!this.apiKey.trim() && !this.selected.configured) { this.error = '请填写当前服务商的 API Key'; return; }
      this.saving = true;
      try {
        this.apply(await this.api('/model-settings', 'PUT', {provider: this.provider, model: this.model.trim(), api_key: this.apiKey.trim()}));
        this.notice = '配置已保存，将从下一次请求开始使用。';
      } catch (error) { this.error = error.message; }
      finally { this.saving = false; }
    },
    trapFocus(event) {
      const controls = [...this.$refs.dialog.querySelectorAll('button, input, select')].filter(control => !control.disabled);
      const first = controls[0], last = controls.at(-1);
      if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
      else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
    },
  },
  async mounted() {
    this.$refs.dialog.focus();
    try { this.apply(await this.api('/model-settings')); }
    catch (error) { this.error = error.message; }
    finally { this.loading = false; }
  },
  template: `<div class="model-settings-backdrop" @click.self="!saving && $emit('close')">
    <section ref="dialog" class="model-settings-dialog" role="dialog" aria-modal="true" aria-labelledby="model-settings-title" tabindex="-1" @keydown.esc.stop="!saving && $emit('close')" @keydown.tab="trapFocus">
      <header><div><h2 id="model-settings-title">模型与 API Key</h2><p>选择学习导师使用的模型，随时更新密钥。</p></div><button type="button" aria-label="关闭模型设置" :disabled="saving" @click="$emit('close')">×</button></header>
      <thinking-indicator v-if="loading" label="正在读取模型配置…"></thinking-indicator>
      <form v-else-if="providers.length" @submit.prevent="save">
        <label>模型服务商<select v-model="provider" :disabled="saving" @change="changeProvider"><option v-for="item in providers" :key="item.id" :value="item.id">{{item.name}}</option></select></label>
        <label>选择模型<select v-model="model" :disabled="saving"><option v-for="name in selected.models" :key="name" :value="name">{{name}}</option><option v-if="model && !selected.models.includes(model)" :value="model">{{model}}</option></select></label>
        <label>模型名称<input v-model="model" :disabled="saving" maxlength="100" required pattern="[a-zA-Z0-9][a-zA-Z0-9._:/-]*" placeholder="也可填写账号支持的其他模型 ID" autocomplete="off" /></label>
        <label>API Key<input v-model="apiKey" type="password" :disabled="saving" maxlength="512" :required="!selected.configured" :placeholder="selected.configured ? '已配置；留空保留，输入新密钥即可更换' : '请输入当前服务商的 API Key'" autocomplete="new-password" spellcheck="false" /></label>
        <p class="model-settings-help">{{selected.source==='user' ? '已使用你保存的密钥' : selected.source==='server' ? '当前使用服务器默认密钥，可填写新密钥覆盖' : '当前服务商尚未配置密钥'}}。配置仅对当前账号生效，密钥不会回显。</p>
        <p v-if="provider==='qwen'" class="model-settings-help">千问使用阿里云百炼中国内地（北京）接口，请填写对应地域的 API Key。</p>
        <footer><button type="button" :disabled="saving" @click="$emit('close')">关闭</button><button type="submit" class="model-settings-save" :disabled="saving">{{saving ? '正在保存…' : '保存配置'}}</button></footer>
      </form>
      <p v-if="error" class="model-settings-error" role="alert">{{error}}</p><p v-if="notice" class="model-settings-success" role="status">{{notice}}</p>
    </section>
  </div>`,
  components: {ThinkingIndicator},
};
