# S2 冻结障碍物 LSTM 预测模型

该目录保存 S2 动态障碍物阶段使用的正式冻结 LSTM。它只负责根据障碍物
历史状态预测未来位置，并为动态障碍物扫掠体构造提供输入；PPO 训练期间不
允许更新其参数。

## 正式模型

- 文件：`obstacle_lstm_frozen.pt`
- 来源目录：`outputs/prediction/s2_obstacle_lstm_v1`
- 原始文件：`best.pt`
- 模型格式：`rl_risk_sac.obstacle_lstm.v1`
- 输入：每帧 7 维障碍物状态
- 历史序列：10 帧，30 Hz
- 网络：2 层 LSTM，每层 128 个隐藏单元
- 输出：3 个未来时刻的位置预测
- 训练样本数：100,000
- 训练随机种子：11001

## 预测时刻

- 0.138889 s
- 0.277778 s
- 0.416667 s

## 当前预测评估

评估文件：`lstm_prediction_eval.json`。随机种子41001，每种速度10,000个样本。
该测试使用独立合成轨迹，不依赖物理引擎，也不是S2动态避障策略的评估。

| 障碍物速度 | ADE | FDE | FDE P95 | 最大FDE |
| --- | --- | --- | --- | --- |
| 0.05 m/s | 0.06467 mm | 0.10925 mm | 0.21347 mm | 0.28591 mm |
| 0.10 m/s | 0.11652 mm | 0.19812 mm | 0.39327 mm | 0.62257 mm |

## 使用约束

S2 环境应从 `obstacle_lstm_frozen.pt` 加载该模型，并保持 `eval` 模式及
`requires_grad=False`。该模型不属于 PPO Actor/Critic 优化器，也不得随
S2 避障策略联合训练。

旧指标文件`training_metrics_original.json`已由本次预测评估替换并删除。
冻结模型权重及其归一化参数未修改。
