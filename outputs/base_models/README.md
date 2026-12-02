# 正式基线模型

此目录只保留当前主线需要的权重和总结性评估结果：

- `s0_base_direct29_scaled_cb31_10deg_kp3_h100/`：S0 无障碍到达 Base。
- `s1_shape_count_mix_bidirectional_latched50_base11m/`：S1 形状与数量混合避障策略。
- `s2_obstacle_lstm_frozen_v1/`：S2 冻结动态障碍物预测器。
- `s2_dynamic_lstm_sweep_bidirectional_latched50_base11m/`：S2 动态实验总结，不含重复策略权重。

各目录内的 `README.md` 和 `results_summary.csv` 记录模型合同与主要结果。
使用 `sha256sum -c SHA256SUMS` 校验三份正式权重。
