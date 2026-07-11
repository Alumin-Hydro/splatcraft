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

# 启动Web UI
splatcraft gui
```

## Pipeline

```
📸 照片输入 (≥3张)
    ↓
🔍 COLMAP 预处理 (相机位姿估计 → transforms.json)
    ↓
🎯 3DGS 训练 (nerfstudio splatfacto → ns-export → .ply)
    ↓
┌─────────────────┬──────────────────────┐
│ .ply 泼溅文件    │ Poisson 曲面重建       │
│ (VRChat世界)     │ ↓                     │
│                  │ 减面到目标面数          │
│                  │ ↓                     │
│                  │ CoACD 凸分解碰撞体      │
│                  │ (Unity/VRChat)        │
└─────────────────┴──────────────────────┘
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
splatcraft build <input_dir> [options]

Options:
  -o, --output PATH       输出目录 (default: output)
  -m, --mode MODE         splat | mesh | both (default: both)
                          splat 模式跳过 Mesh 提取和碰撞体生成
  -i, --iterations N      训练轮次 (default: 30000)
  -p, --platform PLAT     pc | quest (default: pc)
  -r, --rank RANK         excellent | good | medium | poor (default: good)
  -v, --verbose           详细日志
```

`--platform` / `--rank` 决定打包时的 VRChat 性能校验标准（三角面数上限），
结果写入 `metadata.json`，超标会在日志中告警。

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
