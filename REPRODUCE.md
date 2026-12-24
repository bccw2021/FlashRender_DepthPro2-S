# 在 NVIDIA GB10 上复现 FlashRender

使用仓库提交 `fb8ac6b` 的 Stage 3 权重和 `example_data/bear`。运行目录为仓库根目录。已准备好本地环境和权重时，运行以下命令即可生成视频、逐帧检查并评估相机轨迹。

```bash
./run-bear.sh
```

生成文件位于 `results/bear/`，包括输入 `input.mp4`、输出 `onpolicy_epoch5_4NFE_cam1.mp4` 和轨迹指标 `onpolicy_epoch5_4NFE_cam1.pose.txt`。再次运行会覆盖同名结果。输入目录中有 82 张图，原始脚本按 4k+1 取前 81 帧。更换输入或分辨率时，使用新的输出目录，避免复用上一次的 ViPE 结果。

## 从零准备环境

本机使用 Linux aarch64、Python 3.12、CUDA Toolkit 13.0、系统 Eigen3 头文件、FFmpeg 和 uv。安装推理与位姿评估依赖时，使用 CUDA 13 的 PyTorch 和 torchvision。注意力计算沿用仓库内置的 PyTorch SDPA 分支。

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match torch==2.10.0+cu130 torchvision==0.25.0+cu130
uv pip install -r requirements-gb10.txt
MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=12.1 uv pip install --no-deps --no-build-isolation -e vipe
```

## 模型

原仓库的 `python download_model.py` 包含三个阶段的权重。只复现最终阶段时，可按下列方式下载。首次运行 ViPE 还会下载相机估计、分割和追踪模型，需能访问 Hugging Face、GitHub、Google Drive 和 Meta 模型源。

```bash
source .venv/bin/activate
export HF_HOME="$PWD/models/hf"
python - <<'PY'
from modelscope import snapshot_download
from huggingface_hub import hf_hub_download, snapshot_download as hf_snapshot
base = "PAI/Wan2.1-Fun-V1.1-1.3B-Control-Camera"
snapshot_download(base, local_dir="models/" + base)
hf_hub_download("byeongjun-park/FlashRender", "onpolicy_epoch_5.safetensors", local_dir="models/checkpoints")
hf_snapshot("Salesforce/blip2-opt-2.7b", local_dir="models/blip",
            allow_patterns=["*.safetensors", "*.json", "*.txt"])
PY
echo '6152ef1bc25fc664674273e628e5a21dbdd9fe9f7a77264c865c3ade8e100a7c  models/checkpoints/onpolicy_epoch_5.safetensors' | sha256sum -c -
```

`--pose-only` 使用原项目的 `eval_rot` 和 `eval_trans`。RotErr 是帧对相对旋转角误差的均值，单位为度。TransErr 是轨迹对齐后的平均位置误差，按目标轨迹最大点间距归一化。单个示例无法代表论文全数据集指标。本环境未包含训练、Dyn-MEt3R 和 MEt3R 所需的全部依赖。

## 本机验证

在 GB10 上用 `HF_HUB_OFFLINE=1 ./run-bear.sh` 验证本地模型。脚本启用 `FLASHRENDER_RELEASE_CACHE=1`，在加载前后通过 Linux 的 `POSIX_FADV_DONTNEED` 提示内核回收本项目权重文件的缓存。PyTorch 2.10.0 会对计算能力 12.1 发出版本范围警告，本次实际完成了 CUDA 推理。

对比视频 `results/bear/comparison.mp4` 左侧是原视频，右侧是生成视频。目标相机向右旋转约 19.9°，熊在中段离开画面。首轮测得 RotErr 为 0.54°。由于此轨迹所有目标相机位置都相同，尺度对齐会退化，TransErr 显示的 0.0 没有评估平移精度的意义。

## comma2k19 条件消融

本机已准备好城市道路素材和原始模型输出，可直接从第二条命令开始。第一条命令按 20 fps 取城市道路片段的前 81 帧，生成原始对照和输入相机缓存。所有命令均从仓库根目录执行。

```bash
./run-comma2k19.sh city
./run-ablation.sh
./run-ablation.sh --evaluate
.venv/bin/python ablation_report/build.py
```

第二条命令用同一个 Stage 3 实例依次生成 14 个视频，默认使用城市片段、四步采样、原地右转约 19.88°。第三条命令对解码后的视频计算像素差与 SSIM，并用 ViPE 评估旋转。第四条命令将城市片段的缩略帧和数据打包为 [离线报告](FlashRender-Ablation.html)。报告中的人工解读只适用于对应的汇总数据。若数据改变，构建时自动略去该段解读。

仅重跑部分条件时先保留同场景的 `baseline`。也可对已准备好的 `night` 或 `highway` 场景使用 `--scene`。单场景的同名视频会被新结果覆盖。

```bash
./run-ablation.sh --scene city --cases no_clip no_text
./run-ablation.sh --evaluate --scene city --cases no_clip no_text
```

输出在 `results/ablation/<scene>/` 下。每组对应一个 MP4 与 JSON。完整评估输出 `metrics.csv` 和 `curves.csv`，子集使用 `_subset.csv` 后缀。部分重跑后，重新执行完整评估与构建可刷新城市报告。使用 `--evaluate --visual-only` 可跳过 ViPE，单独生成画面指标 `frames.csv`。ViPE 输出按视频哈希复用，输入相机缓存则沿用原项目按场景名复用的约定，更换素材时请使用新的场景目录。

- `ssim` 和 `mae` 对比同帧的完整模型输出。`first_ssim` 对比原视频的首帧。`source_ssim` 逐帧对比原视频。`temporal_mae` 为相邻帧的平均绝对差。没有目标视角真值，画面变化量无法直接换算成质量损失。
- `yaw_deg` 是相对首帧的水平转角。`rot_error` 是 ViPE 估计轨迹与各组目标轨迹的全帧对平均旋转误差，单位为度。`static_target` 使用静止目标，额外的 `rot_vs_right` 统一参照原右转轨迹。
- 这些实验在推理时替换条件或清零特征。保留编码器与网络结构，不涉及重新训练。具体干预点见 [ablate.py](ablate.py)，指标实现见 [ablation_metrics.py](ablation_metrics.py)。
- 本次在发现全零初始化会产生近乎纯色的帧后，增加了画面检查。逐帧灰度标准差记录在 `curves.csv` 的 `gray_std` 列。用 `flat_frames` 统计标准差低于 5 的帧数，超过总帧数一半时跳过 ViPE 并将旋转相关列留空。这个阈值用于识别本次画面退化，属于分析者选择。
