# 主线配置

`common.yaml` 是公共片段，单独加载不构成完整实验。使用 `s0.yaml`、`lstm.yaml`、`residual.yaml`、`gate.yaml` 或 `evaluation/` 下的五个完整配置。

历史配方目录和旧路径加载回退已经删除。正式归档 JSON 与正在运行的训练快照不改写，`utils/checkpoint_config.py` 只负责当前权重所需的旧字段转换。参考动作权重使用 `thesis.scene_reference_checkpoint`；当前预生成统一使用 `train.target_scene_prefetch`。

- 不开启 LQR：完整回合末尾连续 5 步达到 5 mm / 0.05 rad，且全程安全。
- 开启 LQR：一步达到同样位姿条件且此前安全即交接；后续精度和完整流程安全单独报告。

LQR 参数独立放在 `../controllers/terminal_lqr.yaml`，只在部署显式启用。`common.yaml` 的环境内部成功保持参数不定义部署成功；部署协议集中在 `rl_risk_sac.deployment.DeploymentTask`。
