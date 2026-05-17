# FUL Flower Base

这是一个面向“联邦遗忘 + DP 类原型恢复 + 可验证机制”的 Flower 仿真实验底座。

核心入口：

- `fulbase/client_app.py`: Flower ClientApp，本地训练、评估、原型统计、DP-SGD/标记钩子预留。
- `fulbase/server_app.py`: Flower ServerApp，启动 FedAvg、自定义策略、保存模型和指标。
- `fulbase/strategies/research_fedavg.py`: 自定义 FedAvg，负责每轮 checkpoint、metrics.json/csv、原型聚合保存。
- `fulbase/unlearning/`: 后续替换遗忘算子的接口目录。
- `fulbase/recovery/`: 后续实现 DP 原型 LDA/QDA 恢复的接口目录。
- `fulbase/verification/`: 后续实现结构化标记与统计检验的接口目录。

快速运行见主回答。
