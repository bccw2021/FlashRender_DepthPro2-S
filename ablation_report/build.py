"""Bundle metrics and 81 frames per condition into one offline viewer."""
import base64
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / "results" / "ablation"
OUT = RESULTS / 'city'
definitions = {
    'baseline': ('完整基线', '所有条件正常，初始化使用 seed 0。复跑与之前城市道路样本的 MP4 哈希相同。'),
    'seed1': ('更换随机种子', '把高斯初始化的 seed 从 0 改为 1。该组仅用于观察一次换种子带来的差异。'),
    'empty_caption': ('BLIP-2 空字幕', '以空字符串替换 BLIP-2 的自动描述，仍然经 UMT5 编码，保留特殊 Token。'),
    'no_text': ('UMT5 文本特征清零', '保留原字幕，在 DiT 的 text_embedding 投影后清零全部文本 Token。交叉注意力的结构和偏置保留。'),
    'no_clip': ('CLIP 首帧特征清零', '清零 DiT 的 img_emb 投影结果，保留图像 Token 的位置和数量。VAE 仍能看到首帧。'),
    'no_video': ('VAE 源视频特征清零', '将源视频的全部 VAE 潜变量 y 置零，保留 CLIP 首帧、字幕、相机条件和 VAE 解码器。'),
    'static_source': ('冻结源相机', '用首帧单位位姿替换每帧源相机外参，保留 ViPE 估计的内参。重新计算相对位姿及源光线。'),
    'focal80': ('焦距缩短 20%', '源和目标共用的 fx、fy 都乘以 0.8，主点及位姿不变。检验对内参偏差的敏感性。'),
    'static_target': ('目标改为静止', '目标相机每帧都设为首帧位姿，重新计算目标光线和相对位姿。这组单独按静止目标评价。'),
    'no_relative': ('相对位姿特征清零', '清零 rel_pose_embedding 输出，保留源 / 目标标记及两路光线特征。'),
    'no_phase': ('关闭相机旋转相位', '30 层的 Q/K 与 V/O 相机相位输出均置零，保留普通时空 RoPE、光线相加和相对位姿。'),
    'no_rays': ('Plücker 光线特征清零', '相机适配器输出置零，源与目标的加性光线条件同时消失，也会让无偏置的相机相位归零。相对位姿仍在。'),
    'no_geometry': ('联合清零几何条件', '同时清零光线适配器和相对位姿投影。仍保留时空位置编码、视角标记和视频内容中的运动线索。'),
    'zero_noise': ('初始噪声清零', '把第一步的目标潜变量从高斯噪声改成全零，仍执行四次更新。这是分布外压力测试。'),
}

def load_frames(case):
    paths = sorted((RESULTS / 'previews' / case).glob('*.webp'))
    assert [p.name for p in paths] == [f'{i:03d}.webp' for i in range(1, 82)], case
    return ['data:image/webp;base64,' + base64.b64encode(p.read_bytes()).decode() for p in paths]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value):
    return float(value) if value else None


def main():
    with (OUT / 'metrics.csv').open() as f:
        rows = {r['case']: r for r in csv.DictReader(f)}
    assert set(definitions) == set(rows)
    curves = {c: [] for c in rows}
    with (OUT / 'curves.csv').open() as f:
        for row in csv.DictReader(f):
            curves[row['case']].append(row)
    subprocess.run(['bash', ROOT / 'encode.sh'], check=True)
    data = {}
    source = RESULTS.parent / 'comma2k19'
    original = digest(source / 'clips' / 'city.mp4')
    for c, (label, info) in definitions.items():
        gen = json.loads((OUT / (c + '.json')).read_text())
        assert gen['case'] == c and gen['seed'] == int(c == 'seed1')
        assert gen['nfe'] == 4 and gen['frames'] == 81 and gen['fps'] == 20
        assert gen['input_sha256'] == original
        assert gen['sha256'] == digest(OUT / (c + '.mp4'))
        if c == 'baseline':
            assert gen['sha256'] == digest(source / 'city' / 'onpolicy_epoch5_4NFE_cam1.mp4')
        stats = {k: number(v) for k, v in rows[c].items() if k != 'case'}
        assert [int(r['frame']) for r in curves[c]] == list(range(81))
        curve = {k: [number(r[k]) for r in curves[c]] for k in ('ssim', 'yaw_deg', 'target_deg')}
        assert abs(sum(curve['ssim']) / 81 - stats['ssim']) < 0.00001
        if stats['yaw_deg'] is not None:
            assert abs(curve['yaw_deg'][-1] - stats['yaw_deg']) < 0.001
        data[c] = dict(label=label, desc=info, stats=stats, curve=curve, frames=load_frames(c))
    with np.load(source / 'city' / 'input' / 'pose' / 'input.npz') as f:
        raw = f['data']
    assert raw.shape == (81, 4, 4) and np.isfinite(raw).all()
    rotation = raw[0, :3, :3].T @ raw[:, :3, :3]
    yaw = np.degrees(np.arctan2(rotation[:, 0, 2], rotation[:, 2, 2]))
    input_curve = dict(ssim=[number(r['source_ssim']) for r in curves['baseline']],
                       yaw_deg=[round(float(v), 4) for v in yaw])
    data['input'] = dict(label='原始输入', desc='ViPE 使用的源视频。相机随车前进，未施加重拍指令。',
                         frames=load_frames('input'), curve=input_curve)
    doc = (ROOT / 'viewer.html').read_text()
    observations = (ROOT / 'observations.html').read_text()
    if digest(OUT / 'metrics.csv') not in observations:
        observations = '<p>指标已更新。请参考表格和曲线解读本次实验。</p>'
    doc = doc.replace('@@OBSERVATIONS@@', observations)
    doc = doc.replace('@@DATA@@', json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False))
    assert '@@' not in doc
    out = ROOT.parent / 'FlashRender-Ablation.html'
    out.write_text(doc)
    print(out, out.stat().st_size)


if __name__ == '__main__':
    main()
