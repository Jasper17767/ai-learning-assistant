import {ReplyMetrics, ThinkingIndicator} from './model-ui.js';

export const CardDialogue = {
  components: {ReplyMetrics, ThinkingIndicator},
  props: {
    cardKey: {type: String, required: true},
    turns: {type: Array, default: () => []},
    send: {type: Function, required: true},
    onSources: Function,
    busy: Boolean,
    opener: String,
    label: {type: String, default: '围绕这张卡片讨论'},
    frames: {type: Array, default: () => []},
    startOpen: Boolean,
  },
  data: () => ({draft: '', waiting: false, error: '', frame: ''}),
  methods: {
    async submit() {
      const question = this.draft.trim();
      if (!question || this.waiting || this.busy) return;
      this.waiting = true;
      this.error = '';
      try {
        await this.send(question, this.frame);
        this.draft = '';
        this.frame = '';
      } catch (error) {
        this.error = error.message;
      } finally {
        this.waiting = false;
      }
    },
    focus() {
      this.$refs.panel.open = true;
      this.$refs.input.focus();
    },
    useFrame(event) {
      const value = event.target.value;
      if (!value) return;
      const card = this.frames[Number(value)];
      this.draft += (this.draft.trim() ? ' ' : '') + card.frame;
      this.frame = card.cluster;
      event.target.value = '';
      this.$refs.input.focus();
    },
  },
  template: `
    <details ref="panel" class="studio-source card-dialogue" :open="startOpen || turns.length > 0">
      <summary>{{label}} <span v-if="turns.length">· {{turns.length}} 轮</span></summary>
      <p v-if="opener" class="card-opener">{{opener}}</p>
      <div v-if="turns.length" class="card-replies" aria-live="polite">
        <div v-for="turn in turns" :key="turn.id" class="card-reply">
          <p><strong>你：</strong>{{turn.question}}</p>
          <small>{{turn.label || turn.type}}<template v-if="turn.role && (turn.mode==='teach' || turn.type==='解释式学习')"> · {{({peer:'同伴',tutee:'学徒',challenger:'挑战者',control:'中性记录'})[turn.role]}}</template></small>
          <p>{{turn.content}}</p>
          <reply-metrics :metrics="turn.metrics"></reply-metrics>
          <button v-if="turn.citations?.length && onSources" type="button" class="studio-link" @click="onSources(turn.citations,0)">查看引用</button>
        </div>
      </div>
      <thinking-indicator v-if="waiting"></thinking-indicator>
      <form class="study-fields card-dialogue-form" @submit.prevent="submit">
        <label>你的问题或解释
          <textarea ref="input" v-model="draft" rows="2" maxlength="2000" :readonly="waiting" placeholder="说说你的判断，或指出具体卡点"
            @keydown.enter="if(!$event.shiftKey && !$event.isComposing){$event.preventDefault();submit()}"></textarea>
        </label>
        <div class="study-buttons">
          <select v-if="frames.length" @change="useFrame" aria-label="插入回答句式">
            <option value="">回答句式（选填）</option>
            <option v-for="(item,i) in frames" :key="item.name" :value="i">{{item.name}}</option>
          </select>
          <button type="submit" class="study-primary" :disabled="waiting || busy || !draft.trim()">{{waiting ? '助教回复中…' : '发送'}}</button>
        </div>
        <p v-if="error" role="alert">{{error}}</p>
      </form>
    </details>`,
};
