# UR5 强化学习到达与避障

主线为 **S0 到达 Base → 障碍物集合编码的 Residual → PPO 二选一门控 → 可选的终端 LQR 精调**。动态场景使用冻结的 LSTM，将预测窗口内的障碍物运动转换成扫掠几何，复用避障策略。

`rl_risk_sac` 是历史包名；当前训练算法为 PPO。`train_static_gate.py` 名称也沿用历史命名，当前支持纯静态场景及静态结构加一个单向运动障碍物。

论文题目为“基于深度强化学习与局部最优控制的机械臂安全运动控制方法研究”。研究材料统一见[论文大纲](docs/设计方案/硕士论文大纲_机械臂强化学习安全避障.md)和[总体设计](docs/设计方案/机械臂安全运动控制总体设计.md)，后者集中说明方法、场景、训练评估与终端 LQR。

## 成功判定与统计

| 部署模式 | 神经网络任务成功 | 后续控制 |
| --- | --- | --- |
| 不开启 LQR（仿真评估默认） | 完整回合结束时，最后连续 5 个决策步位置 ≤5 mm、姿态 ≤0.05 rad，且全程无碰撞、无关节越限 | 完整执行原始回合 |
| 开启 LQR | 首次一步同时满足位置 ≤5 mm、姿态 ≤0.05 rad，且此前全程无碰撞、无关节越限 | 下一步停止 Base、Residual、门控推理，交给 LQR，默认再精调 20 步 |

LQR 的精度达标另行统计：精调阶段最后连续 5 步位置 ≤1 mm、姿态 ≤0.2°，且整个流程安全。该 5 步要求不用于触发交接。交接后候选动作被拒绝时执行零增量，不重新启动网络。

评估 JSON 的 `task.success_criterion`、`task.success_rate` 是主要任务口径；CSV 使用 `task_success` 和同义的 `success`。`rates.safe_complete_episode` 统计整个流程无碰撞、无关节越限，`terminal_lqr.precision_success_rate` 单独统计精调结果。可视化 JSON 对应 `task_success_criterion`、`task_success`、`safe_complete_episode` 和 `terminal_lqr.precision_success`。历史兼容字段 `rl_gate_final_hold_success` / `final_hold_success_rate` 在开启 LQR 时也表示一次位姿达标，分析新结果优先使用 `task` 字段。

环境内部的 `success_hold_steps` 和训练奖励保持原设置；部署的完整回合成功统计由 `src/rl_risk_sac/deployment.py` 统一处理。LQR 开关不会改写训练目标。不同模式的成功率不能直接混比。

## 主线入口

| 用途 | 入口 | 配置 |
| --- | --- | --- |
| S0 Base 训练 | `scripts/core/train_thesis_ppo.py --stage s0` | `configs/mainline/s0.yaml` |
| LSTM 离线训练 | `scripts/core/train_obstacle_lstm.py` | `configs/mainline/lstm.yaml` |
| Residual 续训 | `scripts/core/train_thesis_ppo.py --stage s1` | `configs/mainline/residual.yaml` |
| RL 门控训练 | `scripts/core/train_static_gate.py` | `configs/mainline/gate.yaml` |
| 确定性评估 | `scripts/core/evaluate_thesis_ppo.py` | `configs/mainline/evaluation/*.yaml` |
| 单案例可视化 | `scripts/core/visualize_thesis_ppo.py` | 上述 YAML 或正式模型目录的 JSON |
| 五类 × 静态/动态评估 | `scripts/core/evaluate_target_linear_all.sh` | 五类评估配置 |
| 50M Residual +3M 门控流水线 | `scripts/core/finetune_target_linear_rebalance50m_pipeline.sh` | 启动时快照两个解析后的配置 |
| UR5 CB3 实机预览／回位／到达避障与 LQR | `scripts/hardware/run_ur5.sh` | `configs/hardware/ur5.yaml`，默认只读，见[实机说明](scripts/hardware/README.md) |

当前五类：`clutter` 杂乱空间、`frame` 开放框架、`front_shelf` 前开口货架、`top_box` 顶开口箱体、`multi_shelf` 多层货架。原侧向进入、障碍物之间、交错布置保留为 `clutter` 内部采样模式。历史七类结果不修改。

配置只保留公共片段 `common.yaml`、S0/LSTM/Residual/门控四个角色、五类评估配置，以及独立的 LQR 配置。历史 YAML 和旧路径回退已删除；当前命令使用 `configs/mainline/`。正式归档中的 JSON 和正在运行的训练配置快照保留，加载时集中转换旧字段名。

当前 Residual 配置采用静态 20%、动态混合 80%；布局为杂乱 60%、框架 10%、前开口 5%、顶开口 20%、多层货架 5%。

## 模型和运行

正式模型位于 `outputs/base_models/s2_target_linear_structure_mix_rl_gate/`：

- `motion_policy.pt`：Base 与 Residual。
- `rl_gate.pt`：与上述动作模型绑定的 RL 门控。
- `scene_reference/`：生成动态阻挡场景用的冻结静态参考模型，必须保留。
- `configs/`、评估汇总：正式归档的实验设置与结果。

还需保留 `outputs/base_models/s2_obstacle_lstm_frozen_v1/obstacle_lstm_frozen.pt`。S0 独立归档与训练入口保留用于复现；当前动作检查点已嵌入 Base。替换动作模型后应训练或验证与其匹配的门控，不可任意混用权重。

本机环境：Python 3.13，MuJoCo 4.0.1、PyTorch 2.14.0、NumPy 2.5.3、Gymnasium 1.3.0、SciPy 1.18.1、PyYAML 6.0.3；测试使用 pytest。运行前在仓库根目录设置：

```bash
cd /home/c211/jxf/new/123
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RL_PYTHON=/home/c211/anaconda3/envs/rl/bin/python
```

单个静态杂乱案例，默认完整回合末尾保持 5 步：

```bash
"$RL_PYTHON" scripts/core/visualize_thesis_ppo.py \
  --checkpoint outputs/base_models/s2_target_linear_structure_mix_rl_gate/motion_policy.pt \
  --rl-gate-checkpoint outputs/base_models/s2_target_linear_structure_mix_rl_gate/rl_gate.pt \
  --config configs/mainline/evaluation/clutter.yaml \
  --stage s1 --scene static --seed 41001 --device cpu --wait-on-exit
```

增加 `--terminal-lqr-config configs/controllers/terminal_lqr.yaml` 开启一步达标交接；将 `--scene static` 改为 `--scene hybrid` 测试同类动态场景。完整案例命令见 [可视化命令与成功失败案例](outputs/base_models/可视化命令与成功失败案例.md)。

十组各 1000 回合评估（五类 × 两种运动模式），默认不启用 LQR：

```bash
bash scripts/core/evaluate_target_linear_all.sh 1000
```

使用 LQR 则执行 `EVAL_TERMINAL_LQR=1 bash scripts/core/evaluate_target_linear_all.sh 1000`。每次使用新输出目录；清单会保存成功口径及配置，完成回合会立即写入 `.partial.csv`。

## 公共依赖与清理边界

- `deployment.py`：部署配置、确定性动作候选、二选一门控、两种成功协议。
- `risk/rl_gate.py`、`algorithms/gate_ppo.py`：当前强化学习门控；公共特征及执行契约位于 `risk/common.py`。
- `envs/scene_common.py`：场景对象、运动函数、独立冻结参考策略。
- `envs/dynamic_scene_generation.py`：当前单向动态阻挡场景的参考动作采集和真实碰撞重放验证。
- `envs/target_scene_prefetch.py`：当前动静混合场景预生成；`evaluation_scene_prefetch.py` 用于固定种子评估。
- `envs/scene_reset.py`：同步训练的有界采样失败重试，保留场景类别，不执行 Base 策略筛选。
- `utils/checkpoint_config.py`：读取现有正式权重和训练快照时，将旧参考权重字段转换为 `scene_reference_checkpoint`，去掉退出主线的设置。

旧监督风险分类器及通信接口、旧通用布局生成器、旧纯静态预取/筛选器、旧动作 cutoff/latch/双向加权 API 和专属测试已删除。模型结构、权重、奖励、控制器、几何检测及 LQR 成功协议保留。S0 与 LSTM 训练入口保留用于完整复现实验。

## 模块职责

大文件按职责拆分，命令入口与 `ThesisHomotopyEnv`、`mujoco_backend` 的调用路径保持不变。

| 模块（相对于 `src/rl_risk_sac/`） | 职责 |
| --- | --- |
| `envs/thesis_homotopy_env_reduced_observation.py` | 环境入口与每次决策的物理子步执行 |
| `envs/thesis_setup.py` | 配置检查、控制器和观测／动作空间初始化 |
| `envs/thesis_episode.py` | 回合契约、场景重置、关节状态与世界初始化 |
| `envs/thesis_geometry.py` | 包围体、平面、自碰撞及距离查询，Base 几何预测 |
| `envs/thesis_observation.py` | 策略观测、路径与位姿诊断、信息字段 |
| `envs/thesis_static_obstacles.py` | 场景生成器选择、障碍物实体创建与清理 |
| `envs/physical_obstacle_sampling.py` | 基础图元布局的提议与可行性筛选 |
| `envs/obstacle_sampling_geometry.py` | 采样异常、布局标签与障碍物分离判定 |
| `simulation/mujoco_backend.py` | 对外仿真接口、关节控制、积分及运行时物体操作 |
| `simulation/mujoco_world.py` | 唯一世界注册表、模型编译、原生数据与查看器生命周期 |
| `simulation/mujoco_primitives.py` | 常量、形状、坐标变换与查询模型基础操作 |
| `simulation/mujoco_queries.py` | 原生批量距离、查询计划与接触分类 |
| `training/configuration.py`、`training/ppo_support.py`、`training/episode_statistics.py` | CLI 配置、PPO 采样辅助、恢复随机状态、训练回合与更新日志 |
| `evaluation/statistics.py`、`evaluation/reporting.py` | 评估回合统计、分组指标、JSON／CSV 输出 |
| `visualization/viewer.py` | 多个可视化入口共用的相机控制和目标绘制 |

环境的各个 mixin 使用同一实例状态；仿真模块共享同一个世界注册表，几何查询模块不另建物理世界。训练／评估入口继续负责流程调度，统计模块只消费已执行动作和环境信息，不决定控制或成功条件。

恢复当前检查点的预生成队列时，只有转换后的场景配置一致、原队列签名有效、参考策略和预测器权重一致，才允许字段更名后的队列继续使用；不跳过物理配置校验。
