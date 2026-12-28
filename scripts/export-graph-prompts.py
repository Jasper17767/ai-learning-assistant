import ast, html, importlib, json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0,str(root))
import hashlib
catalog={"online_learning":{"plan_research":["O01 目标规划"],"review_sources":["O04 来源审核","O05 审核复核"],"generate_online_graph":["O06 图谱提取","O07 独立审查","O08 最小修复","O09 规范修复","O10 教学活动"],"evaluate_graph":["O11 图谱验收","O12 复核"]},"agents":{"_extract_knowledge_batch":["D01 文档提取","D02 图谱审核","D03 环路修复"],"design_lessons":["D04 教案生成","D05 教案修复"],"_assess_learning_batch":["C02 检查点评分","C03 理解证据初审","C04 格式重试","C05 学生原话复核","C06 跨概念确认"]},"guided_learning":{"assess":["C01 项目知识证据"]}}
def flatten(node,fn=None,before=10000):
 if isinstance(node,ast.Constant) and isinstance(node.value,str):return node.value
 if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add):return flatten(node.left,fn,before)+flatten(node.right,fn,before)
 if isinstance(node,ast.IfExp):return "［条件 " + ast.unparse(node.test) + "］" + flatten(node.body,fn,before) + "［否则］" + flatten(node.orelse,fn,before)
 if isinstance(node,ast.Name) and fn:
  candidates=[x for x in ast.walk(fn) if isinstance(x,ast.Assign) and x.lineno<before and any(isinstance(t,ast.Name) and t.id==node.id for t in x.targets)]
  if candidates:
   item=max(candidates,key=lambda x:x.lineno);return flatten(item.value,fn,item.lineno)
  raise ValueError("Prompt expression requires runtime variable: "+node.id)
 raise ValueError(ast.unparse(node))
items=[]
for module,functions in catalog.items():
 source=(root/"app"/(module+".py")).read_text(encoding="utf-8-sig");tree=ast.parse(source);loaded=importlib.import_module("app."+module)
 for function,titles in functions.items():
  fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==function)
  calls=sorted([x for x in ast.walk(fn) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id in ("ask","structured")],key=lambda x:x.lineno)
  assert len(calls)==len(titles),(function,len(calls))
  for call,title in zip(calls,titles):
   offset=int(call.func.id=="ask");schema=ast.unparse(call.args[offset+2]);prompt=flatten(call.args[offset],fn,call.lineno)
   items.append({"id":title[:3],"group":title[0],"title":title,"file":"app/"+module+".py","line":call.lineno,"schema_name":schema,"schema":getattr(loaded,schema).model_json_schema(),"context":ast.get_source_segment(source,call.args[offset+1]),"prompt":prompt,"sha256":hashlib.sha256(prompt.encode()).hexdigest()})
def safe(x):return html.escape(str(x),quote=True)
def panel(x):return "<article id=\""+x["id"]+"\"><h3>"+safe(x["title"])+" · "+safe(x["file"])+":"+str(x["line"])+"</h3><h4>实际业务提示词</h4><pre>"+safe(x["prompt"])+"</pre><details><summary>上下文表达式</summary><pre>"+safe(x["context"])+"</pre></details><details><summary>完整 JSON Schema</summary><pre>"+safe(json.dumps(x["schema"],ensure_ascii=False,indent=2))+"</pre></details></article>"
tree=ast.parse((root/"app/online_learning.py").read_text(encoding="utf-8-sig"));fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="collect_sources");assignment=next(x for x in ast.walk(fn) if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="messages" for t in x.targets));system=assignment.value.elts[0];promptnode=next(v for k,v in zip(system.keys,system.values) if k.value=="content");tools=importlib.import_module("app.online_learning").TOOLS;items.append({"id":"O02","group":"O","title":"O02 联网搜索研究员工具提示","file":"app/online_learning.py","line":promptnode.lineno,"schema_name":"TOOLS","schema":tools,"context":ast.unparse(assignment.value.elts[1]),"prompt":ast.literal_eval(promptnode)})
follow=next(x for x in ast.walk(fn) if isinstance(x,ast.Constant) and isinstance(x.value,str) and x.value.startswith("需要至少一次真实搜索"));items.append({"id":"O03","group":"O","title":"O03 搜集不足时追加工具提醒","file":"app/online_learning.py","line":follow.lineno,"schema_name":"已定义工具","schema":tools,"context":"追加到 O02 当前联网工具消息历史","prompt":follow.value})
groups={"O":"联网资料构建图谱","D":"已有文档构建图谱","C":"学生认知证据评估"}
sections="".join("<section><h2>"+title+"</h2>"+"".join(panel(x) for x in items if x["group"]==key)+"</section>" for key,title in groups.items())
css="body{font:15px/1.75 system-ui,Microsoft YaHei,sans-serif;max-width:1100px;margin:auto;padding:20px;background:#f3f6fa;color:#20314a}header,section,article{background:white;border:1px solid #dce3ec;border-radius:9px;padding:18px;margin:15px 0}header{background:#193352;color:white}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6f8;padding:14px;font:13px/1.7 Consolas,monospace}a,summary{color:#285fc4;cursor:pointer}@media print{article{break-inside:auto}}"
out=root.parent/"files"/"知识图谱提示词整理";out.mkdir(parents=True,exist_ok=True)
(out/"知识图谱提示词清单.json").write_text(json.dumps({"count":len(items),"prompts":items},ensure_ascii=False,indent=2),encoding="utf-8")
page="<!doctype html><html lang=\"zh-CN\"><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>知识图谱提示词手册</title><style>"+css+"</style><header><h1>知识图谱生成提示词手册</h1><p>按真实模型调用整理业务提示词、上下文、JSON Schema 和代码位置。认知证据提示用于后续学习过程，不是初次建图。</p><a href=\"知识图谱提示词清单.json\">下载JSON</a></header><section><h2>构建框架</h2><p>联网资料路线：目标和范围规划 → 实际搜索并读取正文 → 资料质量与覆盖审核 → 原子概念提取 → 独立审查 → 条件性修复 → 图谱独立评分。已有资料路线：文档正文分批 → 图谱独立审查 → 关系检查 → 教案设计。认知证据提示属于学习之后。每次最多五轮，未达标不发布。</p><p>prerequisite：基础→后续，表示认知先修；contains：整体→组成部分，持久化后转换为 part_of：部分→整体；is_a：具体类型→一般；related：相关，不等于先修。联网图谱总分必须严格大于95，程序硬检查通过且无关键缺陷。</p></section>"+sections+"</html>"
(out/"知识图谱提示词手册.html").write_text(page,encoding="utf-8")
print(json.dumps({"count":len(items),"html":str(out/"知识图谱提示词手册.html")},ensure_ascii=False))
