# 当前有效训练与评估主线

代码库只保留三个正式阶段：

| 阶段 | 用途 | 正式配置或权重 |
| --- | --- | --- |
| S0 | 无障碍到达 Base | `configs/experiments/paper_full.yaml`；`outputs/base_models/s0_base_direct29_scaled_cb31_10deg_kp3_h100/s0_base.pt` |
| S1 | 1–5 个静态障碍物、形状与数量混合 | `configs/experiments/paper_s1_shape_count_mix_resume10m.yaml`；`outputs/base_models/s1_shape_count_mix_bidirectional_latched50_base11m/s1_baseline.pt` |
| S2 | LSTM 扫掠体动态障碍物 | `configs/experiments/paper_s2_lstm_sweep_count1to5.yaml`；S1 权重与冻结 LSTM 组合 |

通用入口为：

- `scripts/core/train_thesis_ppo.py`
- `scripts/core/evaluate_thesis_ppo.py`
- `scripts/core/visualize_thesis_ppo.py`
- `scripts/core/trace_thesis_ppo_failures.py`
- `scripts/core/train_obstacle_lstm.py`

S0 Base 直接读取 29 维观测。S1 检查点使用 v24 Residual 合同，环境观测 130 维，
准备后输入 138 维，其中包含 8 个 Base 间隙预测；Residual 动作有界。S2 通过
`--allow-stage-transfer` 显式把 S1 策略装入动态环境，并使用冻结的 LSTM 格式 v1。

已经移除的旧设计包括：34 维 Base 迁移、外部 Base 注册与覆盖、路线几何观测、
双区奖励、困难场景复演，以及针对单次实验编写的训练、矩阵评估和诊断脚本。
早期四种配对长方体反事实场景及其可视化参数也已删除。
正式 S0 检查点仍需要 `legacy_base_gated` 奖励模式；这是权重合同的一部分。
S1/S2 使用 `clearance_margin_envelope`。
