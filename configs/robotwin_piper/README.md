# clip_joint_reg · RoboTwin 2.0 双 PiPER

clip_joint_reg 沿用 clip_reg 的 CLIP、6 层视觉语言融合、4 层 Transformer 回归解码器和 12 步动作块。输入是头部、左腕、右腕三路 RGB，以及左右臂的 14 维关节状态。每步输出依次为左臂 6 个目标关节角、左夹爪开度、右臂 6 个目标关节角、右夹爪开度。训练用下一帧的关节状态作监督，14 维统一用 Smooth L1，夹爪在部署时限制到 0～1，关节角保留弧度。首次评估每次观察后执行 4 步动作。

仿真配置采用相距 0.6 米的两台 PiPER，即 `embodiment: [piper, piper, 0.6]`。采集和评估使用同一个场景配置和臂间距。[RoboTwin 配置文档](https://robotwin-platform.github.io/doc/usage/configurations.html)

## 准备官方数据并训练

从 myVLA 项目根目录执行。下载命令会自动准备训练数据。

```bash
uv run scripts/download_data.py --suite robotwin_clean --max-workers 4
HF_HUB_OFFLINE=1 uv run src/myvla/train.py \
  --config configs/robotwin_piper/train_cfg_clip_joint_reg.yaml
```

默认将三个相机 JPEG、关节序列和第一条 `seen` 指令写入 `data/robotwin_piper_clean/` 下的训练 ZIP，每个任务转换后清理临时原包。处理被中断后可以重跑，已完成且来源一致的轨迹会被复用。

已有官方原包时，可运行 `uv run scripts/prepare_robotwin.py --source /原包所在目录` 离线转换。该命令保留传入的源文件。训练目录可通过 `--data-dir` 指定。准备脚本的 `--task` 可重复传入以选择任务，`--max-episodes` 可限制每任务的回合数。小规模验证时可指定单独的 `--output` 目录。`--jpeg-color` 默认按旧版 PiPER 发布包的颜色顺序解码，使用标准 RGB 编码的来源时可以指定 `rgb`。

迁移 clip_reg 时，另加 `--init-checkpoint /path/to/clip_reg_checkpoint.pt`，将路径替换成实际权重文件。这会加载训练过的视觉编码器和可复用的动作头参数，为 PiPER 重新初始化状态输入层、相机嵌入和动作输出层，并用 PiPER 数据重新计算归一化统计。初始优化器从零开始。

## 闭环评估

在 myVLA 项目根目录打开两个终端。第一个终端启动 clip_joint_reg 策略服务：

```bash
HF_HUB_OFFLINE=1 .venv/bin/python -m myvla.policy_server --checkpoint outputs/train/robotwin_piper_clip_joint_reg/checkpoint_40000.pt
```

第二个终端启动评估客户端。入口会准备仿真场景并调用 RoboTwin 环境。

```bash
.venv/bin/python src/myvla/evaluate.py --policy-url http://127.0.0.1:8000 --tasks place_bread_basket --episodes 5 --execute-steps 4 --output-dir outputs/eval/robotwin_piper_clip_joint_reg_smoke
```

适配器使用 RoboTwin 的 `qpos` 控制和任务成功判定，示例使用 `unseen` 指令。记录成功率时注明任务、PiPER 布置、干净或随机化场景配置、检查点和回合数。[RoboTwin 策略部署接口](https://robotwin-platform.github.io/doc/usage/deploy-your-policy.html)
