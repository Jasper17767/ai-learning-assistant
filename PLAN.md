# AI 学习助手原型开发规划

## 目标
围绕课程资料驱动的学习工作台，先实现可离线演示的前后端原型，为后续 RAG、LLM 和持久化服务保留清晰接口。

## 本阶段范围
- 前端复用 `ui-design/example-ui.html` 的工作台交互与视觉结构。
- FastAPI 提供健康检查、课程、会话、消息、脚手架、练习和学习路径接口。
- 消息接口返回可追溯来源，练习接口返回反馈，所有数据以演示数据或内存状态运行。
- 静态页面由 FastAPI 直接托管，支持本地启动。

## 后续迭代
1. 接入 PDF/Word/Markdown 解析与 Chroma 索引。
2. 接入 OpenAI 兼容 LLM，完成问题改写、检索、生成和引用挂载。
3. 使用 SQLite/MySQL 持久化用户、会话、学习记录和图结构。
4. 增加 JWT、上传校验、SSE 流式响应和自动化测试。

## 验收标准
- `python -m app.main` 可启动服务并打开工作台。
- `/api/health`、`/api/courses`、`/api/sessions/{id}/messages`、`/api/exercises/generate` 可用。
- 页面已有的导航、发送、脚手架、练习和来源交互可正常运行。
