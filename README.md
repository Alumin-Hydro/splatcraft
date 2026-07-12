# SplatCraft 📸→🫧→🎮

**Photo → 3D Gaussian Splatting → VRChat Asset**

一键将实物照片转化为 VRChat 可用的 3D 资产。

## 两条路径

| | Splat Mode | Mesh Mode |
|---|---|---|
| **原理** | 直接渲染高斯泼溅 | 转Mesh+物理碰撞 |
| **效果** | 照片级真实感 | 传统3D模型 |
| **物理** | ❌ | ✅ 凸分解碰撞体 |
| **用途** | 世界道具、场景 | Avatar、可交互道具 |
| **VRChat插件** | [VRChatGaussianSplatting](https://github.com/MichaelMoroz/VRChatGaussianSplatting) | VRChat SDK |

## 快速开始

```bash
# 安装（train = nerfstudio 训练后端，gui = Web UI）
pip install -e ".[train,gui]"

# 系统检查（COLMAP / ns-train / ns-export / GPU）
splatcraft check

# 构建（从照片到VRChat资产）
splatcraft build ./my_photos -o ./output

# 也可以直接喂一段视频，自动抽帧
splatcraft build ./my_video.mp4 -o ./output

# 启动Web UI
splatcraft gui
```

## Pipeline

```
📸 照片输入 (≥3张)  或  🎬 视频输入 (自动抽帧)
    ↓
🔍 COLMAP 预处理 (相机位姿估计 → transforms.json)
    ↓
🎯 3DGS 训练 (nerfstudio splatfacto → ns-export → .ply)
    ↓
┌─────────────────┬──────────────────────────┐
│ .ply 泼溅文件    │ 渲染训练视角的深度图        │
│ (VRChat世界)     │ ↓                        │
│                  │ TSDF 融合 → 带顶点色的网格  │
│                  │ ↓                        │
│                  │ 减面到目标面数             │
│                  │ ↓                        │
│                  │ CoACD 凸分解碰撞体         │
│                  │ (Unity/VRChat)           │
└─────────────────┴──────────────────────────┘
    ↓
📦 VRChat Package (资产 + 性能校验 + Unity导入说明)
```

## 硬件要求

- **NVIDIA GPU** ≥ 8GB VRAM (24GB+ 推荐)
- **CUDA** 11.8+
- **RAM** ≥ 16GB
- 推荐：RTX 3090/4090/5090

## CLI 参数

```bash
splatcraft build <input> [options]      # <input> = 照片目录 或 视频文件

Options:
  -o, --output PATH       输出目录 (default: output)
  -m, --mode MODE         splat | mesh | both (default: both)
                          splat 模式跳过 Mesh 提取和碰撞体生成
  -i, --iterations N      训练轮次 (default: 30000)
  -f, --frames N          视频抽帧数 (default: 150；照片目录输入时忽略)
  -p, --platform PLAT     pc | quest (default: pc)
  -r, --rank RANK         excellent | good | medium | poor (default: good)
  -v, --verbose           详细日志
```

`--platform` / `--rank` 决定打包时的 VRChat 性能校验标准（三角面数上限），
结果写入 `metadata.json`，超标会在日志中告警。

### 视频输入

手持视频里大量帧是运动模糊的，而糊掉的帧对 SfM 来说比没有还糟——COLMAP 在上面找不到
稳定特征。所以抽帧**不是均匀抽**：把视频切成 `--frames` 个时间窗，每个窗里取拉普拉斯
方差最高（最锐利）的那一帧。抽出的帧留在 `<output>/.splatcraft_work/frames/`，可以直接查看。

帧数是个权衡：帧越多重叠越好，但匹配是穷举的、代价按 O(n²) 涨（150 帧 ≈ 1.1 万对）；
同时窗口变小，能挑的余地也变小。视频较短时可以调低 `--frames` 换取更狠的清晰度筛选。

## 依赖

| 组件 | 用途 | 安装 |
|------|------|------|
| COLMAP | 相机位姿估计 | [colmap.github.io](https://colmap.github.io) (需在 PATH 中) |
| nerfstudio | 3DGS训练 + .ply导出 | `pip install -e ".[train]"` |
| Open3D | Poisson Mesh提取、减面 | 随主依赖安装 |
| CoACD | 凸分解碰撞体 | 随主依赖安装 |
| VRChatGaussianSplatting | .ply渲染 | [github.com/MichaelMoroz/VRChatGaussianSplatting](https://github.com/MichaelMoroz/VRChatGaussianSplatting) |

## 一键安装

```bash
bash scripts/install_deps.sh
```

## 为什么不用现成工具？

| 工具 | 问题 |
|------|------|
| KIRI Engine | 云服务，收费，不可定制 |
| Polycam | 同上 |
| Meshy/Tripo3D | 输出Mesh，不支持3DGS |
| 手动 COLMAP+Nerfstudio | 碎片化，需要手动串 6 个步骤 |

SplatCraft 把所有步骤串成一条命令，自动处理中间格式转换、VRChat 性能校验，
并生成 Unity 导入说明。

## License

MIT
