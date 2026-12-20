# myVLA

## 一、简介

　　**myVLA 是一个基于 PyTorch 的轻量视觉—语言—动作（VLA）项目**，支持 LIBERO 和 MetaWorld MT50 上的行为克隆训练与闭环评估。模型使用预训练 CLIP 编码图像和语言，通过可训练的动作解码器预测连续动作块。

![myVLA clip_reg_frozen_f6 模型架构](assets/clip_reg_frozen_f6.png)

模型配置、训练输出和评估目录统一使用小写下划线名称。旧版本与新名称见[模型名称对照](docs/VLA版本.md#模型名称对照)。

## 二、安装教程

### 2.1 克隆工程

　　以下命令以 Linux / Bash 环境为例，需要先安装 Git；正式训练还需要 NVIDIA GPU 和可用的驱动。在终端中克隆仓库并进入项目根目录：

```bash
git clone https://github.com/pengxiang-lu/myVLA.git
cd myVLA
```

　　后续安装、下载、训练和评估命令均在此目录执行。已有工程时直接进入对应目录即可；克隆代码不会下载 LIBERO 数据、CLIP 权重或历史 checkpoint，需按后文单独准备。

### 2.2 安装依赖

　　项目使用 `uv` 管理独立虚拟环境。尚未安装时，先按 [uv 官方安装说明](https://docs.astral.sh/uv/getting-started/installation/)执行：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

　　默认使用 Python 3.10，依赖版本由 `uv.lock` 固定。在项目根目录准备解释器：

```bash
uv python install 3.10
```

训练统一使用 `.venv`，两个仿真评估环境分别安装各自依赖：

| 用途 | 虚拟环境 | 可选依赖组 |
|---|---|---|
| LIBERO / MT50 数据准备、训练和推理耗时测试 | `.venv` | 无 |
| LIBERO 仿真评估 | `.venv-libero` | `libero` |
| MetaWorld MT50 仿真评估 | `.venv-mt50` | `mt50` |

LIBERO 和 MT50 使用的 MuJoCo 版本不同，`libero` 和 `mt50` 不能同时启用。`UV_PROJECT_ENVIRONMENT` 选择环境目录，`--extra` 选择该环境所需的可选依赖，两者需配合使用。

```bash
# 通用训练环境：.venv
unset UV_PROJECT_ENVIRONMENT
uv sync --locked
uv run scripts/doctor.py

# LIBERO 评估环境：.venv-libero
UV_PROJECT_ENVIRONMENT=.venv-libero uv sync --locked --extra libero

# MT50 评估环境：.venv-mt50
UV_PROJECT_ENVIRONMENT=.venv-mt50 uv sync --locked --extra mt50
```

旧的 `sim` 依赖组已改名为 `libero`。已有 `.venv` 可以直接运行 `uv sync --locked`，同步为通用训练环境；`.venv-libero` 应用上述命令新建，不要直接重命名旧虚拟环境。

### 2.3 准备 CLIP 权重

　　下载脚本支持分段续传及校验，默认保存到 `models/clip-vit-base-patch16/`。

```bash
unset UV_PROJECT_ENVIRONMENT
uv run scripts/download_clip.py --workers 4
```

　　如果运行后出现 curl: (28) Connection timed out after 15000 milliseconds 报错，就用下面命令：

```bash
# 生成镜像版下载脚本
sed 's|https://huggingface.co/|https://hf-mirror.com/|g' \
  scripts/download_clip.py > scripts/download_clip_mirror.py

# 使用项目环境下载
uv run scripts/download_clip_mirror.py --workers 2
```

​	两份配置均通过相对路径 `models/clip-vit-base-patch16` 加载本地权重，因此命令应在项目根目录运行；权重放在其他位置时修改 `model.backbone`。`HF_HUB_OFFLINE=1` 可选，用于禁止联网检查。

### 2.4 下载 SigLIP 权重

​	下载脚本支持分段续传及校验，默认保存到`models/siglip-base-patch16-224/`。

```bash
unset UV_PROJECT_ENVIRONMENT
uv run scripts/download_siglip.py --workers 4
```

### 2.5 准备 LIBERO 源码

　　LIBERO 闭环评估需要源码和仿真资源。没有源码时，将官方仓库克隆到默认查找位置；已有源码可跳过克隆，通过 `LIBERO_ROOT` 指定目录。

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
export LIBERO_ROOT="$PWD/third_party/LIBERO"
export MUJOCO_GL=egl
UV_PROJECT_ENVIRONMENT=.venv-libero uv run --extra libero scripts/sim_smoke.py
```

　　本机已有源码可使用 `export LIBERO_ROOT=/home/lpx/python-project/LIBERO`。仿真依赖由本项目管理，无需额外安装上游整份 requirements；仅训练 HDF5 数据时不需要启动模拟器。

### 2.6 Franka FR3 部署

​	已有 FR3 环境可直接复用。首次部署时，可在 Conda 中创建 Python 3.9 环境，并从工程内的依赖清单安装客户端依赖。

```bash
cd ~/myVLA
conda create -n fr3 python=3.9 pip
conda run -n fr3 python -m pip install -r configs/fr3/requirements.txt
```

　　先核对 [config.json](configs/fr3/config.json) 中 `hardware` 下的机械臂控制柜 IP、前视和腕部相机路径，以及 FR3 基座系下的工作空间范围。需要使用其他工位的配置时可传入 `--config 路径`。

## 三、训练

### 3.1 数据准备

​	LIBERO数据准备：

```bash
unset UV_PROJECT_ENVIRONMENT
# 下载spatial
uv run scripts/download_data.py \
  --suite libero_spatial \
  --directory data \
  --endpoint https://hf-mirror.com \
  --max-workers 2 

# 如果要加速下载
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 \
uv run scripts/download_data.py \
  --suite libero_goal \
  --directory data \
  --endpoint https://hf-mirror.com \
  --max-workers 4
```

​	下载命令的 `--suite` 支持 `libero_spatial`、`libero_object`、`libero_goal`、`libero_10`、`libero_90` 和 `libero_100`。其中 `libero_10` 单独下载 LIBERO-10（Long）；`libero_100` 会同时下载 `libero_90` 和 `libero_10`，并分别保存到对应子目录。

​	MetaWorld MT50 数据准备：

　　使用通用训练环境 `.venv`，下载官方 [LeRobot MT50 数据集](https://huggingface.co/datasets/lerobot/metaworld_mt50)的 v3 图像/parquet 数据，训练读取器可直接使用，无需转换为 HDF5。完整原始数据约 45.9GB，默认下载到 `data/metaworld_mt50`。

```bash
unset UV_PROJECT_ENVIRONMENT
# 下载原始数据
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 \
uv run scripts/download_data.py \
  --suite metaworld_mt50 --max-workers 4

# 直接检查原始数据
uv run scripts/inspect_data.py \
  --dataset metaworld --data-dir data/metaworld_mt50
```

　　读取器通过目录中的 `meta/info.json` 自动识别 LeRobot v3 MT50 数据，按需解码 RGB 图像，并将四维动作裁剪到 `[-1, 1]`，与原有转换器一致。目前支持图像/parquet，不支持旧版 v2 或视频存储。已有 HDF5 数据仍可使用；如需转换，保留 `scripts/convert_metaworld.py` 工具。

​	RoboTwin 2.0 PiPER clean 数据下载：

```bash
unset UV_PROJECT_ENVIRONMENT
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 \
uv run scripts/download_data.py --suite robotwin_clean --max-workers 4
```

​	该命令逐任务下载官方 ZIP 并自动转换，默认只保留 `data/robotwin_piper_clean/<任务名>/episode*.v4.zip` 训练轨迹。每个任务完成转换后会清理临时原包。`--max-workers` 控制并行处理的任务数，可用 `--directory /实际路径` 指定数据根目录，用 `--endpoint` 指定镜像。

### 3.2 修改数据目录

​	如果发现当前目录的空间不够用了，需要修改目录为target/data(记得替换为真实路径)，可以按照下面方式修改：

```bash
cd "/path/to/myVLA"

# 在项目原位置建立软链接
ln -s target/data data

# 检查能否访问
ls data
```

​	这样config文件里面的路径都不需要修改了。

### 3.3 LIBERO 模型训练

　　以下示例为 clip_reg 的世界系训练指定独立输出目录。

```bash
unset UV_PROJECT_ENVIRONMENT
uv run src/myvla/train.py \
  --config configs/libero_all/train_cfg_clip_reg.yaml \
  --output-dir outputs/train/libero_all_clip_reg_world
```

　　LIBERO 训练、归一化统计和评估统一使用原始世界坐标系下的末端位姿（`data.libero_frame: world`）。旧世界系 checkpoint 可直接加载；显式标记为 `base` 的旧 checkpoint 需要使用世界系数据重新训练。

### 3.4 MetaWorld MT50 模型训练

　　完成 3.1 节的数据准备后，使用通用训练环境 `.venv` 直接训练 clip_reg：

```bash
unset UV_PROJECT_ENVIRONMENT
HF_HUB_OFFLINE=1 uv run src/myvla/train.py \
  --config configs/metaworld_mt50/train_cfg_clip_reg.yaml
```

　　该配置默认读取 `data/metaworld_mt50`，输出到 `outputs/train/metaworld_mt50_clip_reg`。数据在其他位置时追加 `--data-dir /实际路径/metaworld_mt50`。使用已有 HDF5 时，`--data-dir` 指向实际存放 HDF5 的目录。其他版本可追加 `--dataset metaworld` 使用相同的数据目录。

```bash
HF_HUB_OFFLINE=1 uv run src/myvla/train.py \
  --resume outputs/train/metaworld_mt50_clip_reg/checkpoint_repacked.pt
```

### 3.5 参数设置与断点恢复

　　训练循环运行期间按 `Ctrl+C` 或收到 `SIGTERM` 时，会在当前完整训练步结束后，将模型、优化器、学习率调度器、AMP、EMA（如启用）和随机数状态保存为输出目录中的 `checkpoint_last.pt`，然后退出。请等待保存完成；该文件采用临时文件写入后替换。`kill -9`、断电或进程崩溃无法保证触发保存，此时使用已有的定期 `checkpoint_步数.pt` 恢复。

```bash
unset UV_PROJECT_ENVIRONMENT
HF_HUB_OFFLINE=1 uv run src/myvla/train.py \
  --resume outputs/train/libero_all_clip_reg_8d/checkpoint_last.pt
```

　　恢复时自动读取 checkpoint 中的配置，并从已完成步数继续到原定总步数；需要延长训练时追加 `--steps`，其值是累计目标步数。使用 `checkpoint_last.pt` 恢复时，配置校验和训练状态初始化成功后会自动删除该文件；恢复初始化失败则保留。定期保存的 `checkpoint_步数.pt` 不会自动删除。

　　若中断时完成的训练步恰好达到 `save_every` 保存间隔（或最终训练步），则只保存 `checkpoint_步数.pt`，不重复生成 `checkpoint_last.pt`；下次使用该编号 checkpoint 恢复即可。

　　若要从已有权重开始 EMA 微调，需使用开启 EMA 的配置和 `--init-checkpoint`，并指定新的输出目录；该操作重置优化器和 EMA 更新次数。有 EMA 的初始化 checkpoint 默认使用 EMA 权重作为微调起点。

```bash
# 恢复 LIBERO 训练
unset UV_PROJECT_ENVIRONMENT
HF_HUB_OFFLINE=1 uv run src/myvla/train.py \
  --resume outputs/train/robotwin_piper_clip_joint_reg/checkpoint_last.pt

# 恢复 MT50 训练
unset UV_PROJECT_ENVIRONMENT
HF_HUB_OFFLINE=1 uv run src/myvla/train.py \
  --resume outputs/train/metaworld_mt50_clip_reg_frozen_f6/checkpoint_30000.pt
```

　	如果需要指定训练终止步数，添加--steps参数。

```bash
# 已完成 20,000 步，再追加 20,000 步；从 checkpoint 保存的步数继续到累计 40,000 步
HF_HUB_OFFLINE=1 uv run src/myvla/train.py \
  --resume outputs/train/libero_spatial_clip_reg_frozen_f6/checkpoint_20000.pt \
  --steps 40000
```

　　`--init-checkpoint` 用于加载权重开始新的微调，并重置优化器，两者不能同时使用。已有输出目录会被保护，重新训练请设置新的 `--output-dir`。兼容的旧 checkpoint 仍可用于推理、初始化或续训；旧配置中的验证字段会被忽略。续训会将原验证轨迹纳入训练，并保留 checkpoint 的归一化统计量、优化器、EMA 和原学习率计划。

## 四、评估

　　`evaluate.py` 会读取策略服务器的模型信息，自动选择 LIBERO、MetaWorld MT50 或 RoboTwin。每次切换 checkpoint 时，在策略机终端用 Ctrl+C 结束原服务，再启动对应服务。同机运行时使用示例中的回环地址；跨机器运行见 4.5 节。可用 `--dataset` 显式核对，完整参数见 `uv run src/myvla/evaluate.py --help`。

### 4.1 LIBERO 闭环评估

```bash
# 终端一（策略服务器）
HF_HUB_OFFLINE=1 .venv/bin/python -m myvla.policy_server \
  --checkpoint outputs/train/libero_all_clip_reg_world/checkpoint_8000.pt

# 终端二（仿真客户端）
export UV_PROJECT_ENVIRONMENT=.venv-libero
export LIBERO_ROOT=/home/lpx/Ubuntu\ Project/LIBERO	# 如果LIBERO放在其他位置
HF_HUB_OFFLINE=1 MUJOCO_GL=egl uv run --extra libero src/myvla/evaluate.py \
  --policy-url http://127.0.0.1:8000 \
  --suite libero_all --episodes 10 --execute-steps 12 \
  --output-dir outputs/eval/libero_all/clip_reg_world
```

　　将 `LIBERO_ROOT` 和 `--checkpoint` 改为实际路径。省略 `--tasks` 会评估整个套件；追加 `--tasks 0` 可仅评估单任务，追加 `--video`（或 `--videos`）保存视频到 `ckpt<步数>/seed<seed>/videos/`。Spatial 默认每任务 10 回合、每回合最多 220 个控制步，默认每次执行完整 12 步预测动作后重新观察；使用旧的 8 步 checkpoint 时，需显式设置 `--execute-steps 8` 或更小的值。

​	由于训练好的权重里面用EMA 权重和原始权重，默认使用EMA权重，如果需要显式指定使用的权重类型可以在策略服务启动命令后添加下面参数来指定：

```
--weights ema   # 使用 EMA 权重
--weights raw   # 使用原始权重
```

​	评估的 `--suite` 支持 `libero_spatial`、`libero_object`、`libero_goal`、`libero_10` 和 `libero_all`，不再支持 `libero_90`。使用 `libero_all` 会按上述前四个套件的顺序依次评估同一个 checkpoint。

​	也可以使用bash脚本：

```bash
bash scripts/eval_libero.sh outputs/train/libero_all_clip_reg_32d/checkpoint_8000.pt \
  --suite libero_all --episodes 10 --execute-steps 12 \
  --output-dir outputs/eval/libero_all/clip_reg_32d

bash scripts/eval_libero.sh outputs/train/libero_all_clip_reg_32d/checkpoint_16000.pt \
  --suite libero_all --episodes 10 --execute-steps 12 \
  --output-dir outputs/eval/libero_all/clip_reg_32d

bash scripts/eval_libero.sh outputs/train/libero_all_clip_reg_32d/checkpoint_24000.pt \
  --suite libero_all --episodes 10 --execute-steps 12 \
  --output-dir outputs/eval/libero_all/clip_reg_32d

bash scripts/eval_libero.sh outputs/train/libero_all_clip_reg_32d/checkpoint_32000.pt \
  --suite libero_all --episodes 10 --execute-steps 12 \
  --output-dir outputs/eval/libero_all/clip_reg_32d

bash scripts/eval_libero.sh outputs/train/libero_all_clip_reg_32d/checkpoint_40000.pt \
  --suite libero_all --episodes 10 --execute-steps 12 \
  --output-dir outputs/eval/libero_all/clip_reg_32d
```

### 4.2 MetaWorld MT50 闭环评估

```bash
# 终端一（策略服务器）
HF_HUB_OFFLINE=1 .venv/bin/python -m myvla.policy_server \
  --checkpoint outputs/train/metaworld_mt50_clip_reg/checkpoint_40000.pt

# 终端二（仿真客户端）
export UV_PROJECT_ENVIRONMENT=.venv-mt50

HF_HUB_OFFLINE=1 MUJOCO_GL=egl uv run --extra mt50 src/myvla/evaluate.py \
  --policy-url http://127.0.0.1:8000 \
  --episodes 50 --execute-steps 1 --protocol lerobot \
  --output-dir outputs/eval/metaworld_mt50/clip_reg
```

　　默认评估 50 个任务，每任务 50 回合，每回合最多 500 步。`--protocol lerobot` 使用可复现的随机位置；`--protocol benchmark` 使用 MetaWorld MT50 提供的 goal，每任务最多 50 个。快速检查可追加 `--tasks 0 --episodes 2 --horizon 50`，保存视频使用 `--video`（或 `--videos`）。

　　评估会在每个 episode 完成后原子更新 `progress.json`，按任务名记录从 0 开始的 episode 编号及成功/失败布尔值。中断后使用相同 checkpoint、参数和 `--output-dir` 重新运行，会自动跳过所有已完成回合（包括失败回合），只重跑中断时尚未完成的回合。任务名使用 LIBERO 或 MetaWorld 的实际任务名。全部完成后再次运行会返回汇总，不重复仿真。

### 4.3 RoboTwin 2.0 双 PiPER 闭环评估

​	在策略机的 myVLA 环境加载 clip_joint_reg 权重，在客户端使用已配置的 RoboTwin 仿真环境。先选一个任务试跑 5 回合。

```bash
# 终端一（策略机，在 myVLA 根目录运行）
HF_HUB_OFFLINE=1 .venv/bin/python -m myvla.policy_server \
  --checkpoint outputs/train/robotwin_piper_clip_joint_reg/checkpoint_40000.pt

# 终端二（仿真客户端）
unset UV_PROJECT_ENVIRONMENT
HF_HUB_OFFLINE=1 uv run src/myvla/evaluate.py \
  --policy-url http://127.0.0.1:8000 \
  --tasks place_bread_basket --episodes 5 --execute-steps 4 \
  --output-dir outputs/eval/robotwin_piper/clip_joint_reg_smoke
```

​	正式评估省略 `--tasks`，会从检查点的训练清单读取 37 个任务。每任务 100 回合，共 3,700 回合。

```bash
# 终端二（仿真客户端）
HF_HUB_OFFLINE=1 uv run src/myvla/evaluate.py \
  --policy-url http://127.0.0.1:8000 \
  --episodes 100 --execute-steps 4 \
  --output-dir outputs/eval/robotwin_piper/clip_joint_reg
```

​	默认使用存在的 EMA 权重、`seed=42` 和 `unseen` 指令。可用 `--robotwin-root` 指定本地 RoboTwin 源码，用 `--robotwin-python` 指定仿真环境的 Python。首次运行会把双 PiPER clean 配置复制到 RoboTwin 的 `task_config/`。

### 4.4 推理耗时测试

​	使用 checkpoint 中的模型结构测试 batch=1 的完整动作块推理，无需启动仿真：

```bash
unset UV_PROJECT_ENVIRONMENT
HF_HUB_OFFLINE=1 uv run scripts/measure_inference_time.py \
  --checkpoint outputs/train/libero_spatial_clip_reg_frozen_f0/checkpoint_20000.pt \
  --device cuda --precision fp32 \
  --output outputs/time/libero_spatial_clip_reg_frozen_f0.json
```

具体测量时间流程是：

1.  使用 **单张 GPU、batch=1**，加载 checkpoint，模型进入评估模式并关闭梯度，报告记录实际 GPU 型号。
2.  提前准备固定的合成图像、状态和分词后的语言输入，并放到 GPU。脚本使用 eager 模式，不启用编译或 CUDA Graph；输入准备和传输不计时。
3.  **预热 10 次**，每次推理后同步 GPU。
4.  正式测量 **50 次**：每次开始前同步 GPU，生成完整动作块后再次同步，再记录耗时。
5.  取 50 次耗时的**中位数**作为延迟，同时报告平均值、P95、最小值、最大值和各次耗时。动作长度从 checkpoint 读取；使用当前 LIBERO 配置新训练的模型时，每次生成 **12 步动作**，旧的 8 步权重仍生成 8 步。

​	计时包含视觉编码、语言编码、融合、动作头及 GPU 上的动作反归一化、夹爪转换和裁剪；不包含模型加载、输入准备和传输、输出拷回 CPU、通信或环境执行。为包含完整语言编码，脚本绕过正常评估的语言缓存，每次重新执行文本编码器。

​	默认使用 FP32；可通过 `--precision fp16` 或 `bf16` 测试混合精度，通过 `--warmup` 和 `--runs` 调整预热与测量次数。输出的每秒动作块预测次数由中位延迟换算，不代表机械臂实际控制频率。

### 4.5 真机评估

​	策略服务器运行 myVLA 推理服务，真机客户端运行 FR3 客户端。两台机器通过 HTTP 通信。以下命令中的 `POLICY_IP` 需替换为真机客户端能访问的策略机局域网地址。

​	在**策略服务器**上运行下面命令获取服务器局域网IP：

```bash
ip -4 -br addr
```

​	**策略服务器**：在 myVLA 根目录运行 LIBERO 策略，监听该网卡的 8000 端口。

```bash
POLICY_IP=10.204.33.195
.venv/bin/python -m myvla.policy_server --host "$POLICY_IP" --port 8000 \
  --checkpoint outputs/train/libero_all_clip_reg_world/checkpoint_8000.pt
```

　　**真机客户端**在 FR3 主机的 myVLA 根目录运行。客户端直接使用 `franky-control` 读取机器人状态并执行动作，使用 OpenCV 采集相机图像。部署时只需准备 myVLA 工程和 FR3 Python 环境。

　　坐标映射和动作参数位于同一文件的 `mapping` 下。客户端使用 `policy_world_T_fr3_base` 将控制柜基座系下的位姿映射到策略世界系，并将预测目标换回控制柜坐标执行。工具变换、动作缩放和步长也由该文件配置。

　　在真机主机打开终端，把 `POLICY_IP` 换成策略服务器的可达地址。如果 FR3 环境的解释器安装在其他目录，将 `FR3_PYTHON` 指向实际的 Python。

```bash
cd ~/myVLA
POLICY_IP=10.204.33.195
FR3_PYTHON="${FR3_PYTHON:-$HOME/miniconda3/envs/fr3/bin/python}"
"$FR3_PYTHON" scripts/fr3_client.py --policy-url "http://${POLICY_IP}:8000" --instruction 'pick up the bread' --mode rollout --chunks 20
```

　　`preview` 读取图像和状态，打印预测动作转换后的法兰目标。实际评估时将 `--mode preview` 改为 `--mode rollout`。每轮预测的整个动作块按顺序执行完后，客户端再采集下一次观测。`--chunks` 指定预测块数，终端每个 Block 显示一行进度条。日志保存在 `outputs/eval/real/fr3/` 下的本次运行目录，追加 `--video` 会在同一目录保存录像。
