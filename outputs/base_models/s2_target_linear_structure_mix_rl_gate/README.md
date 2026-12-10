# 当前正式基线：静态结构与单向动态障碍物

归档日期：2026-12-09。当前动作模型与门控必须成对使用。

**场景分类更新（2026-12-10）**：当前将侧向进入、障碍物之间到达、交错杂乱统一为“杂乱空间 `clutter`”，与四种结构环境构成五类。新增 `configs/clutter.json` 用于合并后的场景；原三种摆法在内部随机采样。下方 14 组结果保留评估时的原分类和统计口径，未改写成新分类的测试结果；后续全场景入口改为五类静态／动态共 10 组。

- `motion_policy.pt`：冻结 Base＋最新 Residual，累计 54,931,584 步。
- `rl_gate.pt`：本轮 3,000,000 步的配套门控，每步选择纯 Base 或 Base＋Residual，允许反复切换。
- `results_summary.json`：14 组、14,000 回合的正式结果与成功精度、失败统计。
- `evaluations/`：七类静态、七类动静混合场景各 1000 回合的原始 JSON／CSV，逐字节保留；原路径表示评估时的来源。
- `configs/`：已展开并修复依赖路径的七类评估配置，`top_box.json` 保留本轮 1024 次目标生成预算。
- `visualization_cases.json`：七类动态场景各一个成功案例。
- `scene_reference/`：生成场景必须使用的冻结静态参考动作模型和参考门控，不是当前部署策略；不得用当前动态策略替换参考权重，否则生成的评估场景会改变。
- `archive_manifest.json`：原始文件哈希、精简导出后的哈希、依赖与核验信息。
- `verification.json`：归档模型对七个成功案例的实际回放核验。

保留 `../s2_obstacle_lstm_frozen_v1/obstacle_lstm_frozen.pt` 作为冻结预测器。动态障碍物恰好一个，以 0.05 m/s 沿固定直线单向匀速移动，输入扫掠窗口为未来 0.2–0.416667 秒。本轮结果不代表往返运动或多动态障碍物的性能。

成功标准：全程无碰撞、无关节越限，完整 100 个决策的最后连续 5 步满足位置误差 ≤5 mm、姿态误差 ≤0.05 rad。使用 `rl_gate_task_success`；通用 `success` 和最终单帧达标率不是这个口径。

| 场景 | 静态成功率 | 动静混合成功率 | 动静混合碰撞率 |
| --- | ---: | ---: | ---: |
| 侧向进入杂乱 | 97.7% | 68.8% | 30.8% |
| 障碍物之间到达 | 99.2% | 84.1% | 15.4% |
| 交错杂乱 | 96.8% | 68.0% | 30.6% |
| 开放框架 | 94.3% | 89.5% | 10.5% |
| 前开口货架 | 97.0% | 93.7% | 6.3% |
| 顶开口箱体 | 99.6% | 76.6% | 18.7% |
| 多层货架 | 98.4% | 95.1% | 4.9% |
| 总体 | 97.57% | 82.26% | 16.74% |

每组种子都是 41001–42000；不同场景共享种子不代表相同几何。框架允许绕行，穿越开口的成功数量单列。动态框架有一个成功回合的实测加速度异常峰值，详见汇总中的 `motion_outlier`，原因尚待复核。

归档仅去掉优化器、随机状态和后台场景队列等训练载荷，全部网络参数已逐项验证与原始最新检查点一致。门控的策略文件哈希同步绑定到精简后的动作文件，其余执行契约不变。适合评估及作为微调初始化；精确恢复训练应使用原始 `outputs/ppo/s2_target_linear_fused_fast_pipeline_20261208_144233/` 检查点。

在仓库根目录运行动态框架成功案例：

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/home/c211/anaconda3/envs/rl/bin/python scripts/core/visualize_thesis_ppo.py \
  --checkpoint outputs/base_models/s2_target_linear_structure_mix_rl_gate/motion_policy.pt \
  --rl-gate-checkpoint outputs/base_models/s2_target_linear_structure_mix_rl_gate/rl_gate.pt \
  --config outputs/base_models/s2_target_linear_structure_mix_rl_gate/configs/frame.json \
  --stage s1 --scene hybrid --seed 41420 --device cpu \
  --playback-speed 0.7 --wait-on-exit
```

对其他场景替换 `configs/{场景}.json` 和 `visualization_cases.json` 中对应种子即可。静态评估使用同一对权重、对应配置及 `--scene static`。`--stage s1` 表示网络结构，`--scene hybrid` 表示静态环境加单动态障碍物。

在 `outputs/base_models` 内执行 `sha256sum -c SHA256SUMS` 校验归档。
