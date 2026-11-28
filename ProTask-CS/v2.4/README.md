# 四模块 IT 客服系统

从桌面 v2.4 重构。主流程负责会话状态，模块不导入 main，也不修改调用方传入的状态。

```text
main.py
  PrePolicy.run → Query + Trigger
  如果需要新证据：Retriever.search → KnowledgeTree.build
  PostPolicy.run → Policy + Response
  使用数据集真实客服回复维护下一轮历史
```

## 文件职责

- `main.py`：单轮调度、会话状态、离线回放、并发运行、保存及续跑。
- `modules/pre_policy.py`：问题理解、证据路由，内置两份 prompt。
- `modules/retriever.py`：检索参数检查和案例整理。
- `modules/knowledge_tree.py`：知识树生成，内置 prompt。
- `modules/post_policy.py`：动作决策、按指定案例生成回复，内置两份 prompt。
- `services/config.py`：全部服务地址、模型、超时、重试、并发和默认路径。
- `services/client.py`：LLM / Retriever 请求、JSON 解析和请求重试。

## 运行

需要 Python 3.9+。在此目录执行：

```bash
python3 -m pip install -r requirements.txt
python3 main.py --data /实际路径/带caseID对话.json --output results/all_sft.json
python3 main.py --data /实际路径/带caseID对话.json --limit 2 --batch-size 2
python3 -m unittest -v
```

默认数据路径为 `data/10/带caseID对话.json`。当前收到的源目录没有数据文件，因此没有复制或生成业务数据。输入格式仍为 `{dialog_id: {"text": [{"用户": "..."}, {"客服": "..."}]}}`。

服务必须在运行机器上可达；部署时修改 `services/config.py`。默认复用原来的 8860/8861/8862、8848–8850 和 8089。batch-size 表示同时运行的对话数量，各对话内部按顺序执行。

## 单独使用模块

```python
from modules.retriever import Retriever
cases = Retriever().search('VPN连接失败', '用户: VPN连接失败')

from modules.knowledge_tree import KnowledgeTree
tree = KnowledgeTree().build('VPN连接失败', '用户: VPN连接失败', cases)

from modules.pre_policy import PrePolicy
from modules.post_policy import PostPolicy
from main import init_memory
state = init_memory()
pre = PrePolicy().run('VPN连接失败', state)
# 主流程负责提交 pre['issue_state'] 并更新证据，再调用 PostPolicy。
state['issue_state'] = pre['issue_state']
state['evidence_state'] = {'active_cases': cases, 'topic_structure': tree}
post = PostPolicy().run('VPN连接失败', state)
print(post['policy'], post['response'])
```

模块支持注入 client；client 实现 `call_llm(service, prompt, data, validate=None)` 或 `call_retriever(query, history)`。提取模块时同时带走 `services/` 即可，不需要主流程。PrePolicy/PostPolicy 所需 state 字段可参照 `init_memory()`。各 prompt 可通过构造参数覆盖。

## 与 v2.4 的差异

保留 SFT Query、上一轮树反馈、证据复用、只在重新检索时建树、Policy 指定案例、真实客服历史回放，以及按 dialog_id 续跑。

统一 Trigger 输入为提示词要求的 current_query。网络请求增加显式超时；Trigger 与 Response 增加输出校验。对话失败不写入完成结果，成功对话继续保存，进程最终以非零状态报告失败。单轮在状态副本执行，文件保存使用临时文件替换。

移除未使用的旧检索实现、original Query 实验分支、外置 prompt 读取、重复解析逻辑、逐服务 CLI 参数、冗余请求包装和旧 timing/meta 输出。需要切换服务时统一改 config。并发由原来的分阶段批处理改为按对话并发，因此请求顺序和耗时会不同；模型输出不保证逐字一致。

树与 Policy 保留原有宽松业务校验，以免此次结构整理改变评测口径：尚未强制校验树的案例覆盖、子集关系或 Policy 推荐 ID 是否存在。输出保留 turns/final_memory 和核心字段，但不承诺与旧版所有辅助字段完全兼容。

## 验证范围

模拟测试覆盖多轮回放、证据复用、树反馈下一轮 Query、真实历史写回、调用方状态隔离和故障传播。未连接华为服务，真实部署需先用少量对话验证模型协议、上下文长度和 Retriever 返回字段。
