# UR5 实机连接

首轮设备为 UR5、CB3 PolyScope 3.15.8。正式控制入口为 `run_ur5.sh`／`control_ur5.py`，配置为 `configs/hardware/ur5.yaml`。训练或仿真脚本不直接发送到实机。只读程序不创建 `RTDEControlInterface`，不上传 URScript，不发送上电、制动释放、程序运行、I/O 或运动指令。

## 统一控制入口与参数

| 阶段 | 各关节指令速度上限 | 指令加速度上限 | 决策与伺服周期 |
| --- | --- | --- | --- |
| 回到训练初始关节角 | 5°/s | 5°/s² | 原生异步 `moveJ`，持续监测 |
| Base 到达 | 5°/s | 20°/s² | 网络 0.4 秒，底层 125 Hz |
| Base＋Residual 避障 | 5°/s | 20°/s² | 门控可每 0.4 秒反复切换 |
| 终端 LQR | 1°/s | 5°/s² | LQR 0.4 秒，底层 125 Hz |

运动参考共用一个 `BoundedJointMotionController`，保留训练中的比例增益 3、0.5 Hz 滤波和 0.4 秒五次平滑。Base 动作保持原来的 ±3°，Residual 保持归档模型的 ±6°；最终执行量先合成关节目标，再由速度与加速度约束执行，不能把动作幅度当成每步必须走完的角度。底层使用 `speedJ`，参数均换算为 rad/s 和 rad/s²。

默认启用 LQR：神经网络阶段最多 250 步／100 秒，首次一步位置 ≤5 mm、姿态 ≤0.05 rad 且此前所有监测通过，就交给 LQR。交接后停止 Base、Residual 和门控推理，保留速度及控制器历史。过渡期间按正常加速度限幅减速到 1°/s 范围，再应用精调加速度 5°/s²；它不是把当前速度瞬时截断。精调最多 20 步／8 秒，位置 ≤1 mm、姿态 ≤0.2° 连续保持 5 步后制动，制动后还需满足精度才计整体成功。

`--no-lqr` 使用完整回合规则：250 步全部执行，最后连续 5 步满足 5 mm／0.05 rad。短暂中途到达不提前结束。神经网络首次达标与整套流程成功分开记录；LQR 失败或后续监测异常会令整体成功为假。

模型和门控仍按归档的原始 100 步契约加载校验。实际运动预算独立延长至 250 步；门控前 100 步继续使用训练时的剩余时间编码，第 100 步起该输入为 0，与已完成的 250 步仿真评估一致。日志分别记录训练时长和部署预算。

实机 LQR 针对速度执行接口的名义模型计算新增益：30 维状态包含关节参考误差、低通后的实测速度和控制器历史。默认速度响应时间常数 0.04 秒是显式名义参数，尚未实机辨识。局部关节参考由实测 TCP 误差与 Jacobian 更新，以反馈修正名义 URDF 的定位差异；每步增量不超过 1°，局部关节参考偏移不超过 0.15 rad，离开 20 mm 局部区域时停止。没有复用 MuJoCo 的动力学增益；名义闭环极点检查不构成实机稳定性证明。

实机低速参数与归档模型的 30°/s、130°/s² 不同。加载时先严格核验原始模型、几何及门控契约，显式记录硬件适配：网络和门控的归一化仍用训练尺度，Base 后间隙预测使用实机控制器的 5°/s、20°/s²。归档权重和训练／仿真评估契约未改写。这种低速迁移的避障与门控性能尚未实机验证。

### 使用命令

以下命令从仓库根目录执行。封装脚本复用现有训练 Python 和独立 RTDE 环境，不安装或更改训练依赖。可用 `UR5_PYTHON`、`UR5_RTDE_SITE` 指定其他机器的解释器和 RTDE 包目录。上电、制动释放及异常后的恢复通过示教器人工操作；脚本要求 RUNNING／NORMAL 和零 TCP 偏置。

只读查看回位目标，或在现场授权后执行回位：

```bash
bash scripts/hardware/run_ur5.sh home
# 下行会产生真实运动；先按操作约定说明动作并获得现场授权。
bash scripts/hardware/run_ur5.sh home --execute
```

回位目标固定为 `[60, -90, 90, -90, -90, -120]` 度。回位是直接关节运动，需检查沿途空间；提供 `--scene` 时也会持续检查已测静态物体。回位不是避障规划，不在任务结束后自动回位。

只读预览 Base＋LQR 的上移 20 mm 任务：

```bash
bash scripts/hardware/run_ur5.sh preview --mode base \
  --goal configs/hardware/goal_up20mm.json
```

在现场授权后执行同一任务：

```bash
bash scripts/hardware/run_ur5.sh run --mode base \
  --goal configs/hardware/goal_up20mm.json --execute
```

完整 Base＋Residual＋RL 门控＋LQR，先提供实际测量的障碍物文件：

```bash
bash scripts/hardware/run_ur5.sh preview --mode gated \
  --goal configs/hardware/goal_up20mm.json \
  --scene outputs/hardware/measured_obstacles.json

# 下行会产生真实运动，使用的是同一测量文件。
bash scripts/hardware/run_ur5.sh run --mode gated \
  --goal configs/hardware/goal_up20mm.json \
  --scene outputs/hardware/measured_obstacles.json --execute
```

动态任务使用同一命令，`--scene` 指向视觉程序持续更新的跟踪数据文件。首轮速度上限 0.01 m/s，单个动态长方体沿固定直线单向运动，姿态保持不变；LSTM 及 0.2–0.417 秒扫掠编码与归档模型一致。

所有 `run/home` 命令不加 `--execute` 都只做预览；`preview --execute` 会被拒绝。任务要求各关节起点与固定训练初始角度之差 ≤0.1°，不满足时先独立回位。一次执行只包含一个目标，不后台重试、自动重新启动或自动循环。

### 目标与障碍物输入

相对目标 `{"relative_translation_m": [0, 0, 0.02]}` 默认沿实机 **UR Base** 坐标轴，姿态保持当前值。可加 `"frame": "training_world"` 明确使用训练世界轴。绝对目标可使用 `{"frame": "ur_base", "tcp_pose_m_rotvec_rad": [x, y, z, rx, ry, rz]}`，单位与 RTDE／示教器零 TCP 位姿一致；也可使用 `frame/position_m/quaternion_xyzw`，`ur_base` 表示零 TCP 姿态，`training_world` 表示训练 `wrist_3_link` 姿态。策略仅接受训练固定目标姿态附近的目标。相机坐标不能直接填作基座坐标。

障碍物格式参考 `configs/hardware/obstacles_static_example.json`；其中数字仅演示字段，必须替换成实测值。`obstacles_empty.json` 只用于已确认没有外部障碍物的场景。`mode: static` 表示人工测量且任务过程中不移动；`mode: tracked` 表示连续视觉跟踪，包含以下顶层字段：

| 字段 | 定义 |
| --- | --- |
| `format` | 固定 `ur5_obstacles_v1` |
| `frame` | `ur_base` 或 `training_world`；旋转也必须对应同一坐标系 |
| `mode` | `static` 或 `tracked` |
| `observed_at_unix_s` | 跟踪模式的实际采集时间，使用电脑 Unix 秒时间，不能给旧观测重打新时间 |
| `sequence` | 跟踪包更新时递增的整数；同一编号的数据必须保持不变 |
| `obstacles` | 物体列表，包含固定 ID、形状、位姿、半尺寸及动态标志 |

每个物体包含 `id`、`kind`（box/sphere/cylinder/capsule）、`position_m`、`quaternion_xyzw`、`half_extents_m`、`dynamic`。球的三个半尺寸均为半径；圆柱和胶囊局部 Z 为轴向，X/Y 均为半径，胶囊 Z 半尺寸包含两端半球。框架、箱体和货架按各板件输入，最多 7 个外部几何体，加安装平面占用模型的 8 个集合槽位。

动态物体另含 `history`，每行是 `{"observed_at_unix_s": ..., "position_m": [...]}`。启动前需覆盖至少 0.3 秒窗口，建议 30 Hz、至少 10 帧；最低 10 Hz，时间严格递增且只能包含当时已观测数据。代码按训练方式重采样，使用相对时间避免 Unix 大时间戳转 float32 后损失精度。跟踪位置建议上游滤波；当前速度由最近约 0.3 秒数据拟合。预测不读取任何未来实测位置。

视觉程序在完成相机到 UR Base 标定后，可调用 `rl_risk_sac.hardware.scene.publish_scene(path, packet)` 原子替换文件。接口已接入，D435i 的识别、外参标定和实际测量仍由视觉端提供。任务中只接受固定物体 ID、尺寸和动态标志，位姿可随跟踪更新；新增、丢失、改变尺寸或跟踪数据超过 0.15 秒都会停止，重测后再启动。

### 监测、日志与验证边界

每个伺服循环检查真实反馈时效、模式、关节位置、实测速度，以及当前测量几何下的自碰撞、安装平面和外部间隙。当前碰撞检查使用当前物体，不能被未来扫掠体替代。默认物体尺寸额外膨胀 10 mm，外部停止间隙 20 mm、自碰撞间隙 5 mm、平面间隙 30 mm；这些是名义几何监测阈值，不能替代未知实物或工具的碰撞检测。

实测速度超过 6°/s、反馈超过 0.1 秒不更新、控制循环卡顿超过 0.1 秒等情况会停止并退出。指令速度／加速度限制不是实际运动的严格物理保证。通信看门狗配置为 10 Hz，正常制动期间继续更新看门狗；故障时优先停止，异常停止不承诺沿正常精调加速度减速。已知 J6 小幅静止抖动保留在原始实测日志里，不强制每次把实际速度等到完全为零才允许回位完成。

每次运行在 `outputs/hardware/ur5_时间/` 新建目录，包含 `summary.json` 和逐条 `trace.jsonl`：模型 SHA、训练／实机参数差异、目标、门控选择与偏好（不是风险概率）、交接、实测 q/qdot/TCP、指令速度／加速度、间隙、循环耗时及异常原因。已有目录不会覆盖。成功表示该次任务的位姿和已接入监测达标，不代表通过独立外部测量证明的绝对精度。

代码核对使用保存状态时可以传 `--state-json 路径`，该参数只允许预览，不能与真实执行组合；不执行离线场景轨迹试跑。测试文件 `tests/test_hardware_*.py` 使用模拟通信并禁止真实 socket 连接，覆盖单位、坐标、观测、门控尺度、动态历史、LQR 交接、制动清理与故障退出。

此前的 `ur5_base_reach.py` 和 `ur5_move_*.py` 是首轮 5°/s、5°/s² 接入测试记录对应的入口。后续统一使用本节的 `run_ur5.sh`，避免混用历史参数。

## 使用实机运动参数进行仿真评估

下列入口只运行 MuJoCo，不连接 UR5。五类环境分别评估静态和单动态障碍物混合场景，默认每组 100 回合，共 1000 回合：

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/home/c211/anaconda3/envs/rl/bin/python -u scripts/core/evaluate_hardware_parameters.py \
  --episodes 100 --concurrency 4
```

需要延长低速任务预算时添加 `--neural-steps 250`，即网络阶段最多 100 秒，LQR 仍最多 20 步。此选项仅修改仿真评估预算；保留原场景参考的 100 步生成过程，以及门控原 100 步时间编码（100 步后剩余时间输入保持 0），便于与此前轨迹对照。

采用当前归档 Base＋Residual＋RL 门控，先核验原契约，再将神经控制限幅改为 5°/s、20°/s²，LQR 改为 1°/s、5°/s²，单向动态障碍物改为 0.01 m/s。保留输入归一化，Base 间隙预测使用降速后的控制器。场景生成仍由归档参考策略及其原伺服参数认证。输出目录含配置快照、模型哈希、逐回合 CSV 和汇总。原评估采用末尾连续 5 步成功且动态速度为 0.05 m/s，对比时需注明口径变化。

该入口验证运动参数迁移，LQR 仍按 MuJoCo 局部模型设计；不模拟 D435i 误差，也不执行实机看门狗和全部实机停止条件，不能当作整套真实硬件系统的验证结果。

## 网络

示教器进入“设置机器人 → 网络”，选择“静态地址”，应用下表配置。网线直连控制柜 Ethernet 口与电脑 `enp8s0`；`enp9s0` 保留校园网。

| 设备 | IP | 掩码 | 网关／DNS |
| --- | --- | --- | --- |
| UR5 | 192.168.50.2 | 255.255.255.0 | 0.0.0.0 |
| 电脑 `ur5-direct` | 192.168.50.10 | 255.255.255.0 | 不设置网关，不作为默认路由 |

电脑的 NetworkManager 配置 `ur5-direct` 已建立；链路接通后自动启用。排查命令：

```bash
ip -brief address show enp8s0
ip route get 192.168.50.2
ping -I enp8s0 -c 3 -W 1 192.168.50.2
```

`NO-CARRIER` 是物理链路问题，需检查插口和线缆；设置 IP 不能解决。Dashboard 端口 29999，RTDE 端口 30004。本程序按 CB3 的 125 Hz 请求输出，通信频率不等于实测稳定频率。

## 独立环境与状态读取

本机已安装独立环境 `/home/c211/.venvs/ur5`，Python 3.13，`ur_rtde==1.6.6`。没有改动训练环境。其他机器可通过标准 venv 安装本目录 `requirements.txt`。

在仓库根目录运行：

```bash
/home/c211/.venvs/ur5/bin/python scripts/hardware/ur5_status.py \
  --ip 192.168.50.2 \
  --output outputs/hardware/ur5_connection/status.json
```

无需 `PYTHONPATH=src`；仅使用 Dashboard 时加 `--dashboard-only`。RTDE 连接与退出由子进程限制等待时间，默认 10 秒。输出包含软件版本、型号、电源模式、安全模式、程序状态、关节角与速度、TCP 位姿与速度、时间戳更新及速度缩放。

角度单位为 rad，额外输出关节角的度数。TCP 前三项为基座坐标下的米，后三项为旋转向量 rad，不是欧拉角；TCP 定义受当前安装配置影响，接入仿真工具坐标前需核对。`POWER_OFF` 时即使通信正常也不能把全零关节读数当作真实运动起点。

## 后续运动接入

用户操作约定：每次实机运动前，先说明具体动作、幅度或目标、速度及加速度，并等待用户明确确认后执行。未确认时仅允许读取状态或进行离线准备；禁止通过初始化控制接口、上传或启动程序等方式隐式触发运动。启动器、后台任务和故障重试也必须遵守这一约定。

在示教器及现场核对关节上电状态、工具／负载／TCP、活动空间和停止方式后，再读取实际构型。首次运动需给出具体目标、速度和加速度，由现场确认后执行；状态脚本没有运动入口。

`ur5_move_j1.py` 仅将 J1 设为 60°，其余关节保持读取到的实际角度，指令速度为 5°/s、加速度为 5°/s²。默认只读预览，只有显式 `--execute` 才创建控制接口并上传程序。执行需匹配 `outputs/hardware/ur5_connection/j1_path_check.json` 中已检查的起点（各关节误差不超过 0.5°）；该离散仿真检查不包含现场物体、工具或线缆。脚本监测状态、超时、速度和非目标关节偏移，异常时尝试停止，不代替独立急停。每次执行仍须遵守上述现场确认约定。2026-12-10 经用户现场授权完成一次 J1 回位，记录为 `outputs/hardware/ur5_connection/j1_move_60deg.json`。

`ur5_move_training_home.py` 使用相同的执行与停止逻辑，将六关节设为 `[60, -90, 90, -90, -90, -120]` 度；要求 J1 已在 60° 附近，匹配 `full_home_path_check.json` 中已检查的起点和目标。默认仍是只读预览，实际运动须显式 `--execute` 及事先现场授权。2026-12-10 经用户授权完成其余关节回位，记录为 `outputs/hardware/ur5_connection/training_home_move.json`，用时约 23.2 秒，完成时各关节读数与目标之差均小于 0.01°。这不是独立测量的绝对关节或末端定位精度。

网络正常和 `NORMAL` 安全模式不等于现场无障碍或允许运动。接入现有模型前还需验证关节与工具坐标、实机伺服执行周期、动作限幅、停止／失联处理和仿真参数差异。仿真末端 LQR 增益不能未经实机模型验证直接沿用。

## S0 近距离到达测试

`ur5_base_reach.py` 是独立的实机入口，只用归档的 29 维 S0 Base，不接 Residual、门控或 LQR。要求机器人已处于固定训练初始关节角，各轴读数误差不超过 0.1°，活动 TCP 偏置为零。目标从该起点的实测 TCP 上移 20 mm，姿态保持不变；最多 50 次决策、每次 0.4 秒，底层通过 `speedJ` 发送受限速度参考，周期目标为 8 毫秒。指令速度上限 5°/s、加速度上限 5°/s²，保留训练中的比例增益、滤波和五次过渡。指令约束不等于实测速度、加速度的严格物理上限。

UR 控制器基座到训练世界坐标的固定旋转，以及零 TCP 到 `wrist_3_link` 的固定旋转均取自训练 URDF。关节角用于平面和自身几何查询，实测 TCP 用于末端位置、姿态及误差输入；29 维输入和训练实现做过一致性核对。脚本默认只读预览一次动作，不执行离线轨迹试跑；显式 `--execute` 才会上传并运行控制程序，执行仍须遵守事先通知及现场授权约定。

只读预览命令：

```bash
PYTHONPATH=src:/home/c211/.venvs/ur5/lib/python3.13/site-packages \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
/home/c211/anaconda3/envs/rl/bin/python -u scripts/hardware/ur5_base_reach.py \
  --ip 192.168.50.2 \
  --output outputs/hardware/ur5_connection/base_reach_preview.json
```

2026-12-10 用户现场授权实测已完成：3 次网络动作，含制动及末端复核约 2.57 秒，停止后位置误差 3.25 mm、姿态误差 0.01253 rad，记录到的峰值关节速度 3.60°/s。记录为 `outputs/hardware/ur5_connection/base_reach_up20mm.json`。这是单次近距离硬件测试，达标后制动并复核，未使用仿真正式评估的完整回合末尾保持规则。用户确认 J6 的小幅静止抖动为已知设备现象，原始实测速度保留在日志中。

参考：[UR 官方直连网络设置](https://docs.universal-robots.com/Universal_Robots_ROS2_Documentation/rolling/doc/ur_client_library/doc/setup/network_setup.html)、[CB 系列 Dashboard](https://www.universal-robots.com/articles/ur/dashboard-server-cb-series-port-29999/)、[ur_rtde 收发接口](https://sdurobotics.gitlab.io/ur_rtde/pages/getting_started/quick_start.html)。
