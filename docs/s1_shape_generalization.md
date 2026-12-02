S1 障碍物形状泛化摸底
====================

运行（项目根目录）：

```bash
bash scripts/core/evaluate_s1_shape_generalization.sh --episodes 1000 --num-envs 16 --seed 51001
```

模型固定为 `outputs/base_models/s1_shape_generalization_bidirectional_latched50_base11m/s1_baseline.pt`，
使用检查点内的冻结 Base、归档的固定五障碍物配置和完整 `bidirectional_latched` 控制参数。
不开始训练，不改动归档模型。依次评估 box、cylinder、sphere、capsule、mixed、ellipsoid、polyhedron，
各 1000 回合。每组种子为 51001～52000；前五组包括前期 200 回合使用的种子，不能将两轮
视为 1200 个独立样本。mixed 中仍只按原四种形状等概率抽样。可用 --groups 指定逗号分隔的组。

结果写入新的 `outputs/evaluation/s1_shape_generalization_时间戳/`：
每组包含 JSON、逐回合 CSV、日志，最后生成 `summary.json`。
汇总成功条件：回合结束位置误差 <=5 mm、姿态误差 <=0.05 rad；安全成功还要求全回合无碰撞。
这与环境严格 success 指标分别统计。接管前后碰撞回合数允许重叠。

几何契约
--------

新增形状组的真实物理、八包围体距离/方向、子步过程奖励、Base 反事实预测、端点/路径/
物体间距检查，均使用相同原生凸形状。胶囊尺寸含端部半球，落地位置按真实形状沿世界 Z
的支撑高度计算。全长方体组保留原有生成路径，作为原模型的回归对照。
网络输入结构、动作及控制参数保持原样，不额外输入形状标签。

仍采用原有尺寸区间、落地/悬空比例、路径相关数量上限、起终点间隙和真实 Base 筛选。
球半径取三个采样半尺寸的均值；圆柱半径取横向两个半尺寸均值；胶囊径向/轴向尺度排序，
保证轴向半尺寸包含半径。原长方体路径不额外消耗随机数。

各形状分别生成并筛选有效场景，同种子不表示完全相同布局。该实验比较同一生成规则下的
任务表现，不是占据体积严格匹配的配对实验。圆滑形状可能更容易通过；如需论文中的
受控形状对比，应另外保存公共场景模板，匹配尺度、实际阻挡程度和可行性后再比较。

单例复现（将 SEED 换为对应 CSV 种子）：

```bash
bash outputs/base_models/s1_five_obb_bidirectional_latched50_base11m/visualize.sh \
  --static-obstacle-shape capsule --seed SEED
```

当前形状扩展支持静态场景，不接受与长方体专用 counterfactual/low_overpass 布局组合。
ellipsoid 是连续随机三个半轴的原生椭球。polyhedron 按八面体、六棱柱、削角长方体三类
等概率采样，半尺寸分别从 0.06、0.10、0.14 m 的网格选择，共 81 个固定凸网格。位置和
姿态连续采样。这些形状未参与原模型训练；本轮也不进行微调。复杂非凸物体暂未纳入。

凸网格由 MuJoCo 正常编译，保留编译器生成的局部惯性坐标变换并在查询与真实几何中一致应用。
不在运行中修改已编译的网格顶点或 BVH。单例可视化沿用 --static-obstacle-shape ellipsoid/polyhedron。
