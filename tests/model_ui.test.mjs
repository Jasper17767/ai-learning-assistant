import {test} from 'node:test';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {ModelSettings, ReplyMetrics, ThinkingIndicator} from '../static/model-ui.js';
import {GuidedWorkspace} from '../static/guided-workspace.js';
import {CardDialogue} from '../static/card-dialogue.js';

const require = createRequire(import.meta.url);
const {compile} = require('@vue/compiler-dom');

test('settings, waiting indicator and reply templates compile with Vue', () => {
  for (const component of [ModelSettings, ReplyMetrics, ThinkingIndicator, GuidedWorkspace, CardDialogue]) {
    const result = compile(component.template);
    assert.doesNotThrow(() => new Function(result.code));
  }
});

test('waiting state spans save and API request and clears after a failed response', async () => {
  const request = {request_id:'test-request',content:'我的问题'};
  const context = {
    state:{version:1,workspace_version:1,files:[]}, pendingRequest:null,
    async saveAll() { assert.equal(this.sending, true); },
    persistDraft() {}, url: value => value,
    async api() { assert.equal(this.sending,true); throw Error('网络中断'); },
  };
  await assert.rejects(GuidedWorkspace.methods.sendRequest.call(context,request), /网络中断/);
  assert.equal(context.sending,false);
  assert.equal(context.pendingRequest,request);
});

test('a successful response stops waiting and clears the submitted prompt', async () => {
  const context = {
    state:{version:1,workspace_version:1,files:[]}, input:'我的问题', attached:2,
    selectionAttachment:{file_id:1}, followLatest:true,
    async saveAll() {}, persistDraft() {}, url: value => value,
    async api() { return {turns:[{metrics:{total_tokens:100}}]}; },
    apply(value) { this.state=value; }, $nextTick(fn) { fn(); }, scrollEnd() {},
  };
  await GuidedWorkspace.methods.sendRequest.call(context,{request_id:'test-request',content:'我的问题'});
  assert.equal(context.sending,false);
  assert.equal(context.pendingRequest,null);
  assert.equal(context.input,'');
  assert.equal(context.state.turns[0].metrics.total_tokens,100);
});

test('the send guard prevents duplicate in-flight requests', async () => {
  await GuidedWorkspace.methods.sendRequest.call({sending:true,saveAll(){throw Error('duplicate request');}},{});
});

test('missing provider usage is clearly distinguished from zero tokens', () => {
  assert.equal(ReplyMetrics.computed.tokens.call({metrics:{total_tokens:0}}),'0 Token');
  assert.equal(ReplyMetrics.computed.tokens.call({metrics:{total_tokens:null,known_total_tokens:0}}),'Token 用量未返回');
  assert.match(ReplyMetrics.computed.tokens.call({metrics:{total_tokens:null,known_total_tokens:50}}),/50 Token（部分调用未返回用量）/);
  assert.equal(ReplyMetrics.computed.duration.call({metrics:{duration_ms:1234}}),'1.23');
});

test('switching providers clears an unsaved key to avoid sending it to the wrong provider', () => {
  const context = {selected:{models:['qwen-plus']},apiKey:'unsaved-deepseek-key',model:'deepseek-chat',error:'',notice:''};
  ModelSettings.methods.changeProvider.call(context);
  assert.equal(context.apiKey,'');
  assert.equal(context.model,'qwen-plus');
});

test('settings save may preserve the existing key and clears sensitive input after saving', async () => {
  let sent;
  const context = {
    selected:{configured:true},provider:'qwen',model:'qwen-plus',apiKey:'',loading:false,saving:false,
    async api(path,method,payload) { sent={path,method,payload}; return {provider:'qwen',model:'qwen-plus',providers:[]}; },
    apply: ModelSettings.methods.apply,
  };
  await ModelSettings.methods.save.call(context);
  assert.equal(sent.payload.api_key,'');
  assert.equal(sent.path,'/model-settings');
  assert.equal(context.saving,false);
  assert.equal(context.apiKey,'');
  assert.match(context.notice,/配置已保存/);
});
