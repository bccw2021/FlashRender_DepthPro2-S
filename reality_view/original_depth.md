# 原版 FlashRender 加入 DepthPro2-S 的推理对照

[逐帧对照页](../results/original_depth/city/index.html) · [原版转向](../results/original_depth/city/cam1/ab_50.mp4) · [随车高位](../results/original_depth/city/high/comparison.mp4)

使用本机已有 comma2k19 城市片段、ViPE 缓存和 Stage 3 检查点。通过原版 `inference.load_video_with_captions` 获取视频、相机条件和 BLIP-2 描述。所有输出均用 832 × 480、81 帧、20 fps、seed 0、any 4 步。保留在线 CLIP、UMT5、Wan VAE、相机编码与 FlashRender DiT。关闭新增分支时不传入任何额外条件。

本次只做推理。DepthPro2-S 来自 `~/depth-pro-2/DepthPro2-S`，以长度 16 的 KVCache 读取同一批 RGB。第 3、6、9、12 层的特征和深度经投影、已有 V1 GeometryAdapter 变成形状为 [1, 32760, 1536] 的残差。只加到 patchify 后的目标 token，每轮复用。50% 和 100% 指该残差的线性系数，不是原图混合比例。该适配器曾在 416 × 256 的 9 帧高位配对上训练过。没有使用 V12、V13 的首帧替换及中层适配器，没有对输出做 RGB 回填或锐化。

## 本机复跑

从项目根目录执行，复用现有 .venv、results/reality/deps、results/reality/raster.so、results/mid/mid_v1/geometry_adapter.safetensors、results/comma2k19 和 models。输出写到 results/original_depth/city，再次执行会更新对应文件。建议分次运行，避免中断后重复已完成的生成。

```bash
bash reality_view/original_depth.sh prepare
bash reality_view/original_depth.sh features
bash reality_view/original_depth.sh render --view cam1 --strengths 0 50 --reuse-cam1-base
bash reality_view/original_depth.sh render --view high --strengths 0 50
bash reality_view/original_depth.sh render --view high --strengths 100
bash reality_view/original_depth.sh compare --view cam1 --strengths 0 50
bash reality_view/original_depth.sh compare --view high --strengths 0 50 100
bash reality_view/original_depth.sh page
```

- cam1 沿用原版的 ViPE 源轨迹及 cam_type=1 目标条件，仅深度投影使用行程位移与 ViPE 位移之比的中位数对齐尺度，约 3.69 米/单位。按像素中心投影到目标、以 Z 缓冲处理遮挡，平均约 11.8% 目标像素有效。该场景不是随车高位。原版输出复用已核验输入哈希、采样设置、描述和两份原版输出哈希的缓存。去掉 `--reuse-cam1-base` 可重算。
- high 的两条轨迹使用同一套名义内参与 comma2k19 的 global_pose，目标相对源光心上移 1.5 米、下俯 10°。深度条件使用 V1 的三角网格投影，平均约 73.7% 有效。新跑的未加深度输出与原有 results/reality/city/flash_mid_4nfe.mp4 的 SHA-256 一致。

## 结果边界

[高位指标](../results/original_depth/city/high/summary.json)使用三份独立 MP4 解码后的 RGB。实拍没有高位真值，表中参考图来自同一个深度模型，只在有效区评估。高位原版、50%、100% 的 MAE 分别为 26.08、19.25、16.11，边缘召回率分别为 31.4%、10.5%、1.9%。检查片尾，三路高位输出均有网格状伪影。原版转向与高位的投影方式和相机运动不同，不能用两种覆盖率直接比较生成质量。
