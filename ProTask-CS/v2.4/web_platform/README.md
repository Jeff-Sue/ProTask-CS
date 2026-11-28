# Web Platform：在线交互与评测平台

同一个 Agent，提供用户聊天和开发者观察界面；逐轮反馈保存为评测数据。

## 启动

在 v2.4 目录执行：

```bash
python3 -m pip install -r web_platform/requirements.txt
python3 -m web_platform.web_gradio
```

浏览器访问运行机器的 7866 端口。默认监听 0.0.0.0，无登录鉴权，适用于内部测试环境。LLM 和 Retriever 地址仍统一从 services/config.py 读取。

## 本版功能

- 从空会话开始动态多轮，实际回复写回历史。
- 用户模式：聊天、对最新回复提交满意或不满意及原因。
- 开发者模式：查看 Query、Trigger、案例、知识树、Policy、分阶段耗时和逐轮轨迹；可选择轮次提交反馈。
- 切换模式共享会话；开发者界面可新建会话。
- 日志写入 web_platform/logs/<session_id>.json，包含执行轨迹及反馈；同轮再次评价覆盖旧评价。
- 本版暂不提供历史导入，避免将仅有文本的历史误当作已恢复完整 Agent 状态。

agent.py 仅适配现有 main.py 的四模块入口；ui.py/styles.py 保留原界面风格。原 project 目录不变。会话彼此独立，服务失败不计入成功轮次，也不追加到对话；提示错误后可重试。日志不是完整会话恢复文件。

尚未连接华为服务或实测 Gradio 页面。部署后先做少量交互，确认模型、案例、树和耗时显示，再进行前端调整。
