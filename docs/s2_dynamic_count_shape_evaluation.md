# S2 动态障碍物评估归档

S2 已完成动态障碍物的零样本评估。正式证据已压缩为总结性结果，不再保留
原 63 组矩阵队列、诊断脚本和中间运行目录。

当前基线使用：

- S1 形状与数量混合策略：`outputs/base_models/s1_shape_count_mix_bidirectional_latched50_base11m/s1_baseline.pt`
- S2 障碍物预测器：`outputs/base_models/s2_obstacle_lstm_frozen_v1/obstacle_lstm_frozen.pt`
- 动态实验总结：`outputs/base_models/s2_dynamic_lstm_sweep_bidirectional_latched50_base11m/`

实验覆盖总障碍物数量、形状以及“1 个动态，其余静态”和“全部动态”两种组成。
障碍物按固定姿态平滑直线往复运动，峰值速度为 0.10 m/s。LSTM 根据历史观测
预测扫掠 OBB；策略与 Base 预测均查询该扫掠体，真实碰撞仍按原生实际形状检测。

后续若需复核，应使用当前通用入口 `scripts/core/evaluate_thesis_ppo.py`、保留的 S2
配置以及显式的 `--allow-stage-transfer`，按研究问题建立小规模评估。旧矩阵脚本已经
删除，避免把大量相似回合误当成新的独立证据。
