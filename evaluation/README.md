# 评估操作说明

- 使用 `.\venv\Scripts\python.exe -m evaluation.judge evaluation/sample.jsonl` 验证召回和拒答计算；样例是人工构造的测量夹具，不是项目效果。将同一批题的实际检索与回答录入 JSONL，分别运行无检索、关键词、混合检索；记录首段和全部结果耗时。真实结果保留题目编号与来源 ID，移除个人标识。加入 --judge 调用 Flash；抽样做双人评分并报告机器与人评的一致性。
- 批判性思维双人独立编码：清晰（表述可理解）、准确（事实与资料一致）、精确（术语和量明确）、相关（直接回应）、深度（处理复杂性）、广度（考虑替代角度）、逻辑（结论由前提支持）、重要性（聚焦关键因素）、公平（公允对待反方）。每维满足记 1，否则记 0；记录引用片段和分歧。先计算 Cohen κ，再复核并汇总。
- Raw TLX 采集：任务后按 0–100 分别填心理需求、身体需求、时间需求、自评表现、努力和挫败；表现统一为 0 最佳、100 最差。记录六维及算术平均，报告原始分和条件差。该说明为采集模板，尚无参与者数据。
- 用 JMeter 打开 health.jmx，运行无鉴权健康检查基线；通过 -Jhost=127.0.0.1 -Jport=8000 -Jusers=5 -Jloops=10 覆盖参数。真实模型并发应单独测量。

## 通用提示词真实模型评测

先运行 `venv/Scripts/python.exe -m pytest tests/test_prompt_generality.py -q` 验证模拟数据流，再在环境变量 `DEEPSEEK_API_KEY` 已设置时运行：

```powershell
.env\Scripts\python.exe -X utf8 scripts/evaluate-generality.py --output evaluation/generality-flash-new-batch --workers 2
```

脚本固定使用 deepseek-flash，输出目录必须是新的目录，保留所有模型原文、实际响应model、usage、五次评分和源码散列。可用 `--case database` 定向运行，但需单独报告，不替换此前失败。教学短文与学生表达为固定测试夹具，只有模型请求是真实的，不将夹具伪装为联网来源。真实结果见 [2026-12-28综合报告](generality-flash-20261228/report.md)。
