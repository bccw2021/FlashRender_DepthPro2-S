# FlashRender 高位视角实验

[打开交互结果](../results/mid/mid_v1/index.html) · [配对清单](../results/mid/pairs.json) · [训练历史](../results/mid/mid_v1/history.jsonl) · [逐片段指标](../results/mid/mid_v1/metrics.csv)

这个实验只考察一个固定的相机外参。上移量相对前视相机光心，随车运动，下俯 10°。OpenCV 的局部 Y 轴指向下，故 `target_c2w = source_c2w @ [Rx(−10°), (0,−1.5,0)]`。合成相机离地高度为 1.45 和 2.95 米。真实数据中使用名义内参与记录设备位姿，未实测光心离地高度。

## 本机复跑

从 FlashRender 项目根目录运行。默认检查点为 `results/mid/mid_v1/best.pt`，只含适配器参数、优化器状态和训练元数据。保留本机已有数据时，以下命令能重做独立测试和城市高分辨率生成，覆盖该次运行的同名评估文件。

```bash
bash reality_view/mid.sh evaluate
bash reality_view/mid.sh full-features --scene city
bash reality_view/mid.sh full-render --scene city
bash reality_view/mid.sh report
```

默认使用固定种子 0、Stage 3 的 `any` 四步采样。打开 `results/mid/mid_v1/index.html` 查看对照。原速生成视频在 `media/city_raw.mp4` 和 `full/city_adapted.mp4`。四宫格慢放视频在 `media/city.mp4` 和 `media/city832.mp4`，包含前视、重投影、基线和训练后生成。所有路径均相对于本次运行目录。高分辨率过程也支持 `night` 和 `highway`，当前报告的额外示例固定为 `city`。

### 从数据开始

- 依赖项目 [GB10 环境和本地权重](../REPRODUCE.md)，需要 g++、ffmpeg、OpenCV、scikit-image 和支持 BF16 的 GPU。
- DepthPro2-S 源码在 `UVE/ml-depth-pro-2/src`，默认模型目录为 `$HOME/depth-pro-2/DepthPro2-S`。首次准备独立依赖用 `bash reality_view/run.sh setup`，本机已就绪。深度提取和 FlashRender 使用不同的依赖搜索路径。
- 读取 `results/comma2k19/{city,highway,night}/source.txt` 指向的本地数据及其所在的完整快照。额外城市演示还读 `results/comma2k19/city/input.mp4`。缺少这些入口时先执行 `bash run-comma2k19.sh`。数据缓存位于 `$HOME/.cache/huggingface/hub/datasets--commaai--comma2k19`。
- 同一个项目中的各次实验共用 `results/mid/{pairs,cached,templates}`。本次配对数据约 3.8 GiB。已有缓存且数据、编码器和处理方式未变时，可从 train 开始。更换数据或权重请保留原实验目录及其缓存副本后重新构建。不要在训练中改写共享数据。

```bash
bash reality_view/mid.sh pairs
bash reality_view/mid.sh cache
bash reality_view/mid.sh templates
bash reality_view/mid.sh train --run mid_repeat
bash reality_view/mid.sh evaluate --run mid_repeat
bash reality_view/mid.sh full-features --scene city
bash reality_view/mid.sh full-render --scene city --run mid_repeat
bash reality_view/mid.sh report --run mid_repeat
```

训练默认 112 步。恢复中断的运行可在原训练命令后加 `--resume`。每 4 步及末步保存 `last.pt`，每 28 步及末步验证并存档，用固定 4 组验证样本的平均潜空间误差选取 `best.pt`。保留未训练的 `untrained.pt` 供回归检查。对于显存紧张的环境可尝试 `--checkpoint-blocks` 以计算换显存。默认 `--grad-steps 4`，改小只反传最后若干步，实验条件会改变。

## 接口与训练

1. [mid_data.py](mid_data.py) 从每个原始道路行程取一段 9 帧短窗，20 fps，首尾相距 0.4 秒。用 global_pose 对齐时间，1164 × 874 缩放至 416 × 312 并居中裁剪到 416 × 256，同时调整内参。另用 [streets.cpp](streets.cpp) 同步渲染两个机位。训练 80 组合成和 32 组道路，验证 10 + 4，测试 10 + 3。隔离场景种子与行程 ID，检查源画面哈希。不同道路行程可能经过相同路段。
2. 只从源窗调用 DepthPro2-S 的 encoder.encode。每窗重置 KVCache(16)，存储四层 `taps[4,9,16,26,384]`。用解码的深度、内参和外参生成 `uv[9,256,416,2]` 与 `z_target[9,256,416]`。无覆盖位置的深度为正无穷。道路目标由同一投影得到，标为 masked_reprojection。合成目标从另一台相机独立渲染，标为 independent_camera。两域的适配器条件都由源帧估计。
3. [mid_cache.py](mid_cache.py) 缓存 CLIP 首帧、统一英文提示的 UMT5、源 y 和目标 goal 的 Wan VAE 潜变量。目标仅参与监督与测量。真实道路无投影处填充 127，掩码在空间上避开空洞邻域，时间上要求整组均有支撑。VAE 的感受野仍可能受填充值影响。
4. [mid_model.py](mid_model.py) 先加载 Wan 与 FlashRender Stage 3，冻结 DiT 后注册 [GeometryAdapter](adapter.py)。四层可学习加权投影至 128 维，按每个 16 × 16 格内有效 UV 的均值采样，融合覆盖率与逆深度，首帧单独成组，其余每四帧平均。零初始化输出投影到 1536 维。通过 [wan_video_new.py](../diffsynth/pipelines/wan_video_new.py) 的可选参数 `geo_residual` 在 patchify 后只加到目标 token。关闭参数保留基线。训练和全分辨率验证分别用 1248 和 4680 个目标 token。
5. [mid_train.py](mid_train.py) 对四步采样末端做潜空间回归。损失为支持区域按通道、位置平均的 MSE 乘域权重，再加 0.001 倍残差均方。合成权重 1，道路 0.5。单样本更新，AdamW 学习率 0.0015、weight decay 0.01、梯度裁剪 1。训练顺序和适配器初始化使用种子 197，噪声种子为 19700 加步数。固定验证探针为 sim_010、sim_011、road_00、road_01。测试不参与选择。

## 如何解读

[mid_evaluate.py](mid_evaluate.py) 使用同一源窗、相机、文本、首帧和噪声对比关闭残差、正常接入、四层特征循环错位 13 列三种情况。错位保留 UV、覆盖率和逆深度，能检查对空间对应的敏感性。它没有重新训练，不能将所有收益归给某一层。测试解码数组在 `eval/*.npz`，指标从这些数组计算，视频和网页预览另有压缩。

[mid_reference.py](mid_reference.py) 构造每个合成测试场景的 65 个机位模板。最近模板用归一化灰度相关性匹配，只衡量构图，不能替代三维标定。道路仅统计和重投影一致的程度，真实遮挡处或新显露面的准确性未知。[mid_full.py](mid_full.py) 另经公开的 WanVideoPipeline 接口运行 832 × 480 短窗，该分辨率不并入低分辨率指标。单一机位、单个测试噪声种子、简化合成街景和三个真实片段不足以说明长视频稳定性、实时性或对任意相机轨迹的泛化能力。仅用于离线可视化研究。


## 诊断与复核

- 若独立评估中断，可以执行 `bash reality_view/mid.sh evaluate --resume`。先核对检查点和推理设置，再检查已经落盘的源、目标哈希与三组输出的可读性，缺失或损坏的样本会重新推理。更换代码或预处理后请从头执行 evaluate。
- 本次补充边缘诊断使用平滑后灰度图上的 Canny 边缘，比较 5 × 5 椭圆邻域内的精确率、召回率和 F1。指标对亮度和位移都敏感。它在观察到第一批输出模糊之后加入，没有用于训练或选择检查点。
- `media/*_combined.mp4` 为额外的后处理。通过前视 RGB 和 UV 生成投影，在覆盖内部保留该图像，靠近空洞处过渡到生成画面。无覆盖处逐像素等于原模型的输出，编码前检查相等。该视频只在合成场景对独立目标计分，结果在 `metrics.json` 的 combined 字段。直接输出和错位对照的指标保持独立。
- 报告生成后执行 `bash reality_view/mid.sh verify`，复核本轮 112 步训练划分、最优检查点、目标 token 注入、测试误差和视频逐帧解码。该复核命令针对本轮固定实验规模。

## 本机首轮结果

本轮训练 112 步，单步耗时中位数 4.38 秒，PyTorch 记录的显存分配峰值 36.06 GiB。选取第 84 步，四组验证探针误差从 0.30292 降至 0.10568。原始平均高度偏差 1.50 米，接入后为 0.55 米，另加投影融合后为 0.15 米。三者在 10 组合成场景中的模板命中数分别为 0、1、7。最近模板匹配对画面纹理和形状也很敏感。

真实道路原始输出的投影区平均 MAE 从 21.92 降到 12.71，但边缘 F1 从 0.286 降至 0.135。城市 832 × 480 的生成画面存在明显模糊，不能声称已准确还原真实高位视角。建议下一轮优先监督物体、路面标线和遮挡边界，在独立配对数据上评估细节与机位误差，并用新的测试片段复核。当前实验没有验证流式推理或车辆控制。

报告生成时另导出纯适配器权重 `results/mid/mid_v1/geometry_adapter.safetensors`，不含主干或优化器。加载示例从项目根目录运行。

```python
from safetensors.torch import load_file
from reality_view.adapter import GeometryAdapter

adapter = GeometryAdapter()
adapter.load_state_dict(load_file("results/mid/mid_v1/geometry_adapter.safetensors"), strict=True)
adapter.eval()
```

实际调用时将适配器与输入放在相同设备上，按 [mid_full.py](mid_full.py) 的 generate 函数把输出作为 `geo_residual` 传入管线。保留默认 FP32 适配器，DiT 使用 BF16。离线融合只在报告里进行。
