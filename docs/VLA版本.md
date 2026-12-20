# myVLA 模型历史

## 模型名称对照

| 旧版本 | 模型名 |
|---|---|
| V1 | `clip_reg_frozen_f0` |
| V1.1 | `clip_reg_frozen_f2` |
| V1.2 | `clip_reg_frozen_f6` |
| V2 | `clip_reg_f0` |
| V2.1 | `clip_reg_f2` |
| V2.2 | `clip_reg` |
| V2.2_plus | `clip_posefm_gripcls` |
| V2.3 | `clip_reg_f8` |
| V3 | `clip_fm` |
| V3.1 | `siglip_reg` |
| V3.2 | `siglip_fm` |
| V3.3 | `clip_diff` |
| V3.4 | `siglip_posefm_gripcls` |
| V4 | `clip_joint_reg` |

## 一、VLA框架：

### LIBERO 输入：一次观测包含什么

每个控制时刻 `t` 取同一时刻的两张图像、一条任务指令和一个 8 维状态向量。下表的形状省略了批次维度。

| 输入 | 形状或格式 | 内容 |
|---|---|---|
| RGB 图像 | `[2, 3, 224, 224]` | 第一路是固定外部相机 `agentview_rgb`，第二路是腕部相机 `eye_in_hand_rgb`。原始图像为 HWC 排列的 RGB，预处理按配置校正上下方向、缩放并归一化。 |
| 任务指令 | 每个样本一条字符串 | 从演示的 `language_instruction` 读取，例如 `pick up the black bowl and place it on the plate`，由对应版本的 tokenizer 编码。 |
| 机器人状态 | `[8]` | 依次为 `[x, y, z, rx, ry, rz, q₁, q₂]`。前三维是末端位置（m），中间三维是末端姿态的轴角旋转向量（方向为旋转轴，模长为旋转角，单位 rad），最后两维分别是两根夹指的滑动关节位置（m）。输入模型前按训练集的均值和标准差逐维标准化。 |

位置和姿态都相对于 **MuJoCo 场景世界系**。例如，本地 LIBERO-Spatial 演示中，Panda 基座位于世界坐标 `(-0.66, 0, 0.912) m`，轴向与世界系一致。此时末端若位于基座坐标 `(0.45, 0, 0.26) m`，对应的训练位置就是 `(-0.21, 0, 1.172) m`。其他场景的基座偏移可不同。

### LIBERO 输出：每一步动作的含义

当前 LIBERO 训练配置从一次观测预测 `[12, 7]` 动作块。第 1 行对应时刻 `t` 的控制指令，后续各行依次对应下一控制步。每行经解码后为 `[Δx, Δy, Δz, Δrx, Δry, Δrz, g]`。

| 分量 | 控制含义 |
|---|---|
| `Δx, Δy, Δz` | 沿世界坐标轴的相对平移指令。解码后每维在 `[-1, 1]`，由 LIBERO 默认 OSC_POSE 控制器按每单位 `0.05 m` 换算。例如 `Δx = 0.2` 对应沿世界 +X 方向的 `0.01 m` 目标增量。 |
| `Δrx, Δry, Δrz` | 相对当前末端朝向的旋转增量，以世界轴表示。控制器将三个分量按每单位 `0.5 rad` 缩放为旋转向量，再更新目标朝向。 |
| `g` | 夹爪指令。解码后 `-1` 表示张开，`+1` 表示闭合。输入中的 `q₁, q₂` 则是观测到的连续关节位置。 |

一次预测 12 步，闭环评估实际采用的步数由 `execute_steps` 决定。例如设为 1 时，只执行第 1 行就重新采集图像和状态，再预测下一块。历史 checkpoint 的动作块长度以其模型配置为准。

### 编码器与其他 Benchmark

clip_reg_frozen_f0、clip_reg_frozen_f2、clip_reg_frozen_f6 冻结 CLIP ViT-B/16 视觉编码器，clip_reg_f0、clip_reg_f2、clip_reg、clip_reg_f8 训练视觉编码器；siglip_reg 换用 SigLIP。文本编码器随骨干选择 CLIP 或 SigLIP，并保持冻结。LIBERO 直接回归版本对前 6 维使用 Smooth L1、对夹爪使用 BCE，轨迹尾部补齐的控制步不参与损失。Flow Matching 等版本的目标函数见后文。

| Benchmark | 图像与状态输入（均另含任务指令） | 当前配置的动作块 |
|---|---|---|
| MetaWorld MT50 | 单路 `corner2` 相机；4 维状态为手部 XYZ 和夹爪开度。 | `[12, 4]`，每步为 XYZ 平移指令和连续夹爪指令，解码范围为 `[-1, 1]`。 |
| RoboTwin 双 PiPER | 头部、左腕、右腕三路相机；14 维状态依次为左臂 6 个关节角、左夹爪开度、右臂 6 个关节角、右夹爪开度。 | `[12, 14]`，顺序与状态相同，每步给出目标关节角（rad）和归一化夹爪开度（0～1）。 |

实现参考：[训练样本读取](../src/myvla/datasets/data.py)、[状态预处理与动作解码](../src/myvla/core/preprocess.py)、[各 Benchmark 的接口定义](../src/myvla/deployment/policy_client.py)。

## 二、CLIP 回归模型：视觉微调与融合深度对比

​	冻结视觉组（clip_reg_frozen_f0、clip_reg_frozen_f2、clip_reg_frozen_f6）冻结 CLIP 视觉编码器；微调视觉组（clip_reg_f0、clip_reg_f2、clip_reg）训练视觉编码器。每个系列分别提供 0、2、6 层双向视觉—语言交叉注意力融合块。文本编码器在六个版本中均冻结。

### 模型结构与训练范围

| 版本 | 交叉注意力融合块 | CLIP 视觉编码器 | 融合层/动作头学习率 | 视觉编码器学习率 |
|---|---:|---|---:|---:|
| clip_reg_frozen_f0 | 0 层 | 冻结 | `1e-4` | — |
| clip_reg_frozen_f2 | 2 层 | 冻结 | `1e-4` | — |
| clip_reg_frozen_f6 | 6 层 | 冻结 | `1e-4` | — |
| clip_reg_f0 | 0 层 | 训练 | `1e-4` | `1e-5` |
| clip_reg_f2 | 2 层 | 训练 | `1e-4` | `1e-5` |
| clip_reg | 6 层 | 训练 | `1e-4` | `1e-5` |

​	六个版本均使用 4 层动作解码器，预测 12×7 动作块。表中融合块位于动作解码器之前，融合块层数不包含动作解码器内部的注意力层。无额外融合块的版本仍通过动作解码器读取多模态 memory。

​	训练范围还包括视觉/语言特征投影、状态 MLP、动作查询及相机/模态嵌入；CLIP 自带的原始投影层和温度参数均冻结，前向未使用。

### 参数规模

| 版本 | 总参数量（M） | 可训练参数量（M） | 冻结参数量（M） | 一套 FP32 完整权重 |
|---|---:|---:|---:|---:|
| clip_reg_frozen_f0 | 154.24 | 4.62 | 149.62 | 588.37 MiB |
| clip_reg_frozen_f2 | 157.40 | 7.78 | 149.62 | 600.42 MiB |
| clip_reg_frozen_f6 | 163.72 | 14.10 | 149.62 | 624.53 MiB |
| clip_reg_f0 | 154.24 | 90.42 | 63.82 | 588.37 MiB |
| clip_reg_f2 | 157.40 | 93.58 | 63.82 | 600.42 MiB |
| clip_reg | 163.72 | 99.89 | 63.82 | 624.53 MiB |

​	相同融合深度的两组版本（clip_reg_frozen_f0/clip_reg_f0、clip_reg_frozen_f2/clip_reg_f2、clip_reg_frozen_f6/clip_reg）结构与总参数量相同，区别在于视觉编码器是否更新。FP32 大小仅指一套完整模型参数，不等于包含优化器、EMA 等状态的 checkpoint 大小。

### 配置与训练目录

​	六个版本的默认训练设置一致：使用全部训练数据、不划分验证集；batch=16、梯度累积=4（有效 batch=64），训练 10,000 步，500 步 warmup，权重衰减 `0.001`，EMA 衰减 `0.999`，每 2,000 步保存 checkpoint。训练期间不计算验证 loss，不启动定期仿真评估。历史训练的实际设置以对应 checkpoint 中的配置为准。

## 三、验证成功率

### 单套件验证成功率

​	以下记录各次评估在 **LIBERO-Spatial** 上的闭环成功率。列头为 checkpoint 的实际训练步数；“—”表示暂无评估结果。模型版本依据评估配置中的架构与 checkpoint 路径判定，不仅依据输出目录名。

| 模型 | 2,000 步 | 4,000 步 | 6,000 步 | 8,000 步 | 10,000 步 |
|---|---:|---:|---:|---:|---:|
| clip_reg_frozen_f0 | 2% | 76% | 89% | 81% | 84% |
| clip_reg_frozen_f2 | 13% | 78% | 80% | 83% | 84% |
| clip_reg_frozen_f6 | 19% | 74% | 80% | 82% | 79% |
| clip_reg_f0 | 26% | 91% | 89% | 87% | 92% |
| clip_reg_f2 | 18% | 70% | 88% | 86% | 85% |
| clip_reg | 26% | 86% | 95% | 91% | 96% |
| clip_reg_f8 | 25% | 86% | 90% | 90% | 88% |

### clip_posefm_gripcls 独立夹爪分类头

clip_posefm_gripcls 沿用 clip_reg 的骨干和动作解码器。每个时间步的解码特征进入两个分支。线性层回归 6 维末端动作，独立的两层 MLP（256 → 256 → 1，中间使用 GELU）预测夹爪闭合 logit。训练时对有效时间步计算位姿 Smooth L1 和夹爪 BCEWithLogits，两项等权相加。推理时以 logit 0 为阈值，输出 12×7 动作块，夹爪闭合为 +1、张开为 −1。

训练配置见 [LIBERO-Spatial](../configs/libero_spatial/train_cfg_clip_posefm_gripcls.yaml) 和 [LIBERO 四套件](../configs/libero_all/train_cfg_clip_posefm_gripcls.yaml)。

### clip_reg 四套件联合训练评估

​	本组使用 6 层双向视觉—语言融合的 clip_reg，视觉编码器参与训练，文本编码器冻结。训练覆盖 LIBERO-Spatial、LIBERO-Object、LIBERO-Goal 和 LIBERO-10。评估使用 EMA 权重、`seed=42`；每套件 10 个任务，每任务 10 次，共 400 次评估。各 checkpoint 均已完成四套件评估。

| 训练步数 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-10 | 总成功次数 | 总体成功率 |
|---|---:|---:|---:|---:|---:|---:|
| 8,000 | 92% | 100% | 96% | 80% | 368/400 | 92.00% |
| 16,000 | 91% | 95% | 95% | 88% | 369/400 | 92.25% |
| 24,000 | 96% | 99% | 98% | 92% | 385/400 | **96.25%** |
| 32,000 | 95% | 98% | 95% | 88% | 376/400 | 94.00% |
| 40,000 | 94% | 94% | 96% | 87% | 371/400 | 92.75% |

### clip_reg MetaWorld MT50 评估

​	本组使用 clip_reg，训练覆盖 MetaWorld MT50 的全部 50 个任务，输入为单相机 RGB 图像和 4 维状态，输出为 12×4 连续动作块。评估使用 LeRobot 协议、EMA 权重、`seed=42`，每次执行 1 步动作（`execute_steps=1`），每回合最多 500 步；任一步出现 `info.success` 即计为成功。每任务评估 50 回合，每个 checkpoint 共 2,500 回合，五个 checkpoint 均已完成，合计 12,500 回合。

| 训练步数 | 总成功次数 | 总体成功率 | 成功率达到 100% 的任务数 |
|---|---:|---:|---:|
| 8,000 | 2,025/2,500 | 81.00% | 21/50 |
| 16,000 | 2,069/2,500 | 82.76% | 23/50 |
| 24,000 | 2,146/2,500 | **85.84%** | 25/50 |
| 32,000 | 2,119/2,500 | 84.76% | 23/50 |
| 40,000 | 2,109/2,500 | 84.36% | 22/50 |

​	当前最高成功率来自 24,000 步检查点，比最终 40,000 步高 1.48 个百分点。以上为单种子评估结果，不能仅据此判断后期下降是否由过拟合导致。

​	数据来源：[MT50 clip_reg 评估日志](../outputs/eval/metaworld_mt50/clip_reg/)，目录格式为 `ckpt<训练步数>/seed42/`。统计已逐项核对 `episodes.jsonl`、`progress.json` 与 `log.json`；总体成功率按成功回合数除以 2,500 计算，与 50 个任务成功率的算术平均值一致。

### 动作头与骨干对照：四套件联合训练评估

​	下表中有完整结果的版本均联合训练 LIBERO-Spatial、LIBERO-Object、LIBERO-Goal 和 LIBERO-10，使用 EMA 权重、`seed=42`，每次执行 12 步动作。每套件 10 个任务，每任务 10 次，即每套件 100 次、每个 checkpoint 共 400 次评估。clip_fm、siglip_fm 和 siglip_posefm_gripcls 的本机训练均完成 8,000、16,000、24,000、32,000、40,000 步评估。siglip_fm 续训后另外评估了 42,000、44,000、46,000、48,000 步。clip_fm 和 siglip_posefm_gripcls 各评估 2,000 次，siglip_fm 评估 3,600 次，合计 7,600 次。clip_fm、siglip_fm、siglip_posefm_gripcls 的 Flow Matching 推理步数为 `flow_steps=10`。

​	以下根据 `episodes.jsonl` 中记录的模型架构、checkpoint 实际步数和评估配置确认版本，并逐项核对 `progress.json`、`episodes.jsonl` 与 `log.json`。总体成功率按四套件成功次数之和除以 400 计算；粗体标出各版本最高总体成功率。这些结果来自四套件联合训练，不混入上面的单套件训练表。

#### clip_fm：CLIP + Flow Matching

| 训练步数 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-10 | 总成功次数 | 总体成功率 |
|---|---:|---:|---:|---:|---:|---:|
| 8,000 | 55% | 78% | 73% | 60% | 266/400 | 66.50% |
| 16,000 | 78% | 94% | 84% | 82% | 338/400 | 84.50% |
| 24,000 | 79% | 96% | 91% | 89% | 355/400 | 88.75% |
| 32,000 | 87% | 100% | 87% | 90% | 364/400 | **91.00%** |
| 40,000 | 89% | 98% | 88% | 88% | 363/400 | 90.75% |

​	本表记录本次在本机重新训练后的 8,000～40,000 步评估，替换此前 6,000～30,000 步的结果。最高总体成功率为 32,000 步的 **91.00%**；原 RTX4090 训练结果保留在下方对应章节。。

#### siglip_reg

四套件配置使用世界坐标系、6 层 Fusion、4 层 Decoder 和 8 个 Attention Heads，闭环结果待训练后评估。

#### siglip_fm：SigLIP + Flow Matching

| 训练步数 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-10 | 总成功次数 | 总体成功率 |
|---|---:|---:|---:|---:|---:|---:|
| 8,000 | 60% | 76% | 69% | 52% | 257/400 | 64.25% |
| 16,000 | 84% | 98% | 77% | 77% | 336/400 | 84.00% |
| 24,000 | 82% | 97% | 88% | 79% | 346/400 | 86.50% |
| 32,000 | 90% | 95% | 90% | 88% | 363/400 | 90.75% |
| 40,000 | 87% | 98% | 95% | 85% | 365/400 | 91.25% |
| 42,000 | 90% | 98% | 94% | 84% | 366/400 | 91.50% |
| 44,000 | 91% | 99% | 92% | 86% | 368/400 | 92.00% |
| 46,000 | 93% | 95% | 96% | 88% | 372/400 | **93.00%** |
| 48,000 | 90% | 99% | 94% | 80% | 363/400 | 90.75% |

​	本表记录本机训练及续训的评估结果。46,000 步的总体成功率最高，为 **93.00%**，比续训前的 40,000 步高 1.75 个百分点。

​	评估使用各检查点的 EMA 权重。逐回合记录位于各套件的 `episodes.jsonl`。[siglip_fm 评估日志](../outputs/eval/libero_all/siglip_fm/)

#### clip_diff：CLIP + Diffusion

​	当前本地已存在 clip_diff 的 8,000、16,000、24,000、32,000 步训练检查点，但尚未找到对应的四套件闭环评估日志，成功率待补充。训练 loss 不作为闭环成功率，缺失结果不记为 0%。

#### siglip_posefm_gripcls：SigLIP + Flow Matching + 独立夹爪分类头

| 训练步数 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-10 | 总成功次数 | 总体成功率 |
|---|---:|---:|---:|---:|---:|---:|
| 8,000 | 61% | 76% | 67% | 58% | 262/400 | 65.50% |
| 16,000 | 73% | 89% | 80% | 73% | 315/400 | 78.75% |
| 24,000 | 83% | 97% | 86% | 80% | 346/400 | 86.50% |
| 32,000 | 93% | 97% | 90% | 85% | 365/400 | **91.25%** |
| 40,000 | 87% | 97% | 86% | 85% | 355/400 | 88.75% |

​	siglip_posefm_gripcls 使用 Flow Matching 预测前 6 维位姿动作，独立分类头预测夹爪开闭。32,000 步的总体成功率最高，为 **91.25%（365/400）**。

​	已逐套件核对 `episodes.jsonl`、`progress.json` 与 `log.json`。[siglip_posefm_gripcls 评估日志](../outputs/eval/libero_all/siglip_posefm_gripcls/)

## clip_fm — Flow Matching 动作头

​	clip_fm 基于 clip_reg，保留可训练 CLIP 视觉编码器、冻结文本编码器、6 层双向视觉—语言融合以及 4 层 Transformer 动作解码器。区别在于解码器接收带噪动作和时间嵌入，输出动作速度场，替代直接回归动作。

## siglip_reg：SigLIP 编码器 + clip_reg 回归动作头

​	siglip_reg 将 clip_reg 的 CLIP 视觉和文本编码器替换为 `google/siglip-base-patch16-224`，保留 6 层双向融合、4 层动作解码器、12 步动作块及原有 Smooth L1 + 夹爪 BCE 损失。视觉编码器继续训练（`1e-5`），文本编码器冻结，融合和动作头学习率为 `1e-4`；四套件配置对齐世界坐标系 clip_reg 的训练参数，每 8,000 步保存一次 checkpoint。

​	适配内容包括：保留 SigLIP 全部 196 个视觉 patch（没有 CLS），文本固定 padding/truncation 到 64 token，不对固定 padding 加 attention mask，使用模型原生文本 pooled output。融合摘要继续使用最后一个 token 的交互残差；SigLIP 的该 token 是固定序列末尾 token。数据与增强接口沿用 CLIP 图像规范，编码器内部先还原 RGB，再转成 SigLIP 的 mean/std=0.5 规范，保证训练、闭环评估及耗时测量一致。


## siglip_fm：SigLIP 编码器 + Flow Matching 动作头

​	siglip_fm 组合 siglip_reg 的 SigLIP Base patch16-224 视觉/文本编码器和 clip_fm 的条件 Flow Matching 动作头。沿用 6 层双向视觉—语言融合、4 层 Transformer 动作解码器和 12 步动作块；视觉编码器参与训练（学习率 `1e-5`），文本编码器冻结，融合模块和动作头使用 `1e-4`。

| 模型 | 编码器 | 动作头 |
|---|---|---|
| clip_reg | CLIP | 直接回归 |
| clip_fm | CLIP | Flow Matching |
| siglip_reg | SigLIP | 直接回归 |
| siglip_fm | SigLIP | Flow Matching |
| clip_diff | CLIP | Diffusion（噪声预测 + DDIM） |

## clip_diff：CLIP 编码器 + Diffusion 动作头

​	clip_diff 基于 clip_reg，保留可训练 CLIP 视觉编码器、冻结文本编码器、6 层双向视觉—语言融合、4 层 Transformer 动作解码器及 12 步动作块。动作查询加入带噪动作投影和时间嵌入，解码器预测噪声，而不是直接回归动作或预测 Flow Matching 速度场。

​	训练采用余弦 DDPM 噪声调度，默认 `diffusion_train_steps: 100`，随机抽取时间步，按 `x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1-alpha_bar_t) * noise` 加噪，使用有效动作步上的噪声预测 MSE。LIBERO 前 6 维沿用原有均值/标准差归一化，夹爪由 `{0,1}` 映射至 `{-1,+1}` 后共同扩散；MT50 四维动作均按连续量处理。轨迹末尾 padding 不计入损失。

​	推理从高斯噪声出发，默认 `diffusion_inference_steps: 10`，使用 DDIM（`eta=0`）逐步去噪。标准化动作不在采样过程中裁剪至 `[-1,1]`；输出沿用现有反归一化、夹爪符号判定及环境动作范围裁剪。更大的采样步数会增加推理开销，效果需实测。

​	单套件与四套件配置分别为 `configs/libero_spatial/train_cfg_clip_diff.yaml`、`configs/libero_all/train_cfg_clip_diff.yaml`。训练参数对齐对应 clip_reg：单套件有效 batch=64、10,000 步；四套件有效 batch=64、40,000 步。本地已有训练检查点，四套件闭环成功率待取得对应评估日志后补充。实现采用条件动作扩散思路，保留本项目原有编码器和归一化方案，不是对 [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) 完整架构的复现。

## 在RTX4090上训练的结果

#### clip_fm：CLIP + Flow Matching

| 训练步数 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-10 | 总成功次数 | 总体成功率 |
| -------- | -------------: | ------------: | ----------: | --------: | ---------: | ---------: |
| 6,000    |            59% |           85% |         70% |       69% |    283/400 |     70.75% |
| 12,000   |            76% |           95% |         86% |       90% |    347/400 |     86.75% |
| 18,000   |            83% |           97% |         83% |       90% |    353/400 |     88.25% |
| 24,000   |            82% |           97% |         90% |       88% |    357/400 | **89.25%** |
| 30,000   |            82% |           97% |         89% |       89% |    357/400 | **89.25%** |

#### siglip_fm：SigLIP + Flow Matching

| 训练步数 | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-10 | 总成功次数 | 总体成功率 |
| -------- | -------------: | ------------: | ----------: | --------: | ---------: | ---------: |
| 6,000    |            44% |           62% |         47% |       33% |    186/400 |     46.50% |
| 12,000   |            68% |           94% |         76% |       66% |    304/400 |     76.00% |
| 18,000   |            79% |           95% |         78% |       83% |    335/400 |     83.75% |
| 24,000   |            84% |           94% |         82% |       88% |    348/400 |     87.00% |
| 30,000   |            85% |           97% |         86% |       86% |    354/400 | **88.50%** |

## 附录：结论

### 数据集验证集划分

​	一开始我是将训练数据集分为90%训练和10%固定验证集，在800固定验证帧上计算loss来作为验证集结果。但是发现按照验证loss选择出的best.pt权重在任务完成上成功率还不如继续训练的。

​	后来我直接不划分训练集和验证集，全部数据用于训练，发现任务成功率会替身大约5%百分点。

### 输出步长

​	需要注意训练的时候要按什么action_chunk大小来训练，评估的时候如果action_chunk小于训练的action_chunk，会截取训练action_chunk的前面部分来作为动作。

