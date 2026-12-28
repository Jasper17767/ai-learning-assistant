import {GuidedWorkspace} from '../static/guided-workspace.js';
import {createRequire} from 'module';
import fs from 'fs';
const require=createRequire(import.meta.url);
const {compile}=require('@vue/compiler-dom');
const page=fs.readFileSync('static/vue-workspace.html','utf8');
const app=page.slice(page.indexOf('<div id="app"'),page.indexOf('<script type="module"'));
for(const [name,template] of [['workspace',GuidedWorkspace.template],['icons',GuidedWorkspace.components.WorkIcon.template],['page',app]]) {
  const errors=[]; const result=compile(template,{onError:e=>errors.push(e.message)});
  try { new Function(result.code); } catch(error) { errors.push(error.message); }
  console.log(name,errors.length ? errors : 'template compiled');
  if(errors.length) process.exitCode=1;
}
