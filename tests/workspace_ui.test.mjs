import {test} from 'node:test';
import assert from 'node:assert/strict';
import {highlightPython, renderLearningText, GuidedWorkspace} from '../static/guided-workspace.js';

test('lesson formatting escapes hostile content in prose, bold, inline code and fenced code', () => {
  const input = '<img src=x onerror=alert(1)>\n\n**<svg onload=alert(2)>**\n\n`<iframe srcdoc="x">`\n\n```python\n</code><script>alert(3)</script>\n```';
  const rendered = renderLearningText(input);
  assert.doesNotMatch(rendered, /<(?:img|svg|iframe|script)\b/i);
  assert.match(rendered, /&lt;img/);
  assert.match(rendered, /<strong>&lt;svg/);
  assert.match(rendered, /<code>&lt;iframe/);
  assert.match(rendered, /<pre><code>&lt;\/code&gt;&lt;script&gt;/);
});

test('formatting keeps code delimiters inside inline code and respects line breaks', () => {
  assert.equal(renderLearningText('`**example**`\nnext'), '<p><code>**example**</code><br>next</p>');
  assert.equal(renderLearningText('first\n\nsecond'), '<p>first</p><p>second</p>');
  assert.match(renderLearningText('```python\nprint("<tag>")\n```'), /print\(&quot;&lt;tag&gt;&quot;\)/);
});

test('Python overlay is safe for strings and comments with HTML', () => {
  const rendered = highlightPython('value = "<img onerror=alert(1)>"\n# </span><script>x</script>\nimport torch');
  assert.doesNotMatch(rendered, /<(?:img|script)\b/);
  assert.match(rendered, /class="py-string"/);
  assert.match(rendered, /class="py-comment"/);
  assert.match(rendered, /class="py-keyword">import/);
});

test('Python highlighting round-trips source text including unicode and trailing lines', () => {
  const code = 'def forward(x):\n    # 输入形状 <28,28>\n    return "&amp; \\""\n\n';
  const roundTrip = highlightPython(code).replace(/<[^>]+>/g, '').replace(/&(?:amp|lt|gt|quot|#39);/g,
    entity => ({'&amp;':'&','&lt;':'<','&gt;':'>','&quot;':'"','&#39;':"'"})[entity]);
  assert.equal(roundTrip, code + '\n');
});

test('retry a lost response reuses the original request key, content and attachment', async () => {
  const original = {request_id:'request-1234', content:'我认为输入是图像。', simulation_id:42};
  let request;
  await GuidedWorkspace.methods.resend.call({pendingRequest:original, send: async value => { request = value; }});
  assert.equal(request.request_id, original.request_id);
  assert.equal(request.question, original.content);
  assert.equal(request.simulation_id, 42);
});

test('file save does not discard a newer local draft while the request is in flight', async () => {
  const context = {
    state:{files:[{id:1,path:'main.py',content:'old',revision:1}]},
    drafts:{1:{content:'submitted',revision:1}},
    url:s=>s, persistDraft(){}, apply(state){this.state=state;},
    async api() {
      this.drafts[1]={content:'newer local edits',revision:1};
      return {files:[{id:1,path:'main.py',content:'submitted',revision:2}]};
    },
  };
  await GuidedWorkspace.methods.saveAll.call(context);
  assert.equal(context.drafts[1].content, 'newer local edits');
  assert.equal(context.state.files[0].content, 'submitted');
});

test('task checks keep their event kind and empty student text when retried', async () => {
  let submitted;
  await GuidedWorkspace.methods.send.call({ready:true,input:'',sendRequest:async r=>{submitted=r;}}, {
    request_id:'project-check-01',kind:'project_review',question:'提交整个项目检查',student_text:'',
    task_id:'task:2',request_task_id:null,simulation_id:null,selection:null,
  });
  assert.equal(submitted.kind,'project_review');
  assert.equal(submitted.task_id,null);
  assert.equal(submitted.content,'');
});

test('selection attachment cannot silently read an edited version', async () => {
  let sent=false;
  const context={saveAll:async()=>{},state:{files:[{id:1,revision:3}]},api:async()=>{sent=true;}};
  await assert.rejects(GuidedWorkspace.methods.sendRequest.call(context,{
    selection:{file_id:1,revision:2,start:0,end:6},
  }), /版本已变化/);
  assert.equal(sent,false);
});

test('section history deletion uses the confirmed session and version and applies only after success', async () => {
  let submitted, closed=false, result;
  const target={sessionId:7,id:'lesson:1',title:'卷积层',version:12};
  const context={sid:7,deleteSection:target,pendingRequest:null,
    api:async (...args)=>{submitted=args;return {turns:[],version:13};},
    apply:value=>{result=value;},$refs:{deleteSectionDialog:{close(){closed=true;}}}};
  await GuidedWorkspace.methods.deleteSectionHistory.call(context);
  assert.deepEqual(submitted,['/sessions/7/sections/lesson%3A1/messages','DELETE',{version:12}]);
  assert.equal(result.version,13);assert.equal(closed,true);assert.equal(context.deleteSection,null);
  context.deleteSection=target;context.api=async()=>{throw Error('状态已更新');};closed=false;
  await assert.rejects(GuidedWorkspace.methods.deleteSectionHistory.call(context),/状态已更新/);
  assert.equal(context.deleteSection,target);assert.equal(closed,false);
});

test('deletion cannot discard a pending request and no-history sections cannot open confirmation', () => {
  let opened=false;
  const context={busy:false,pendingRequest:{request_id:'retry'},state:{version:2,turns:[]},
    sectionHasHistory:()=>true,openDialog:()=>{opened=true;}};
  GuidedWorkspace.methods.requestDeleteSection.call(context,{id:'lesson:1'});
  assert.equal(opened,false);
  context.pendingRequest=null;context.sectionHasHistory=()=>false;
  GuidedWorkspace.methods.requestDeleteSection.call(context,{id:'lesson:1'});
  assert.equal(opened,false);
});

test('new learning dialogue sends an empty course to goal and source preparation', async () => {
  const events=[];
  const context={documents:[],creating:false,perform:async fn=>fn(),refreshList:async()=>{},
    $emit:event=>events.push(event),openDialog:name=>events.push(name)};
  await GuidedWorkspace.methods.openCreate.call(context);
  assert.deepEqual(events,['documents']);assert.equal(context.creating,false);
  context.documents=[{id:1}];events.length=0;
  await GuidedWorkspace.methods.openCreate.call(context);
  assert.deepEqual(events,['createDialog']);assert.equal(context.creating,true);
});
