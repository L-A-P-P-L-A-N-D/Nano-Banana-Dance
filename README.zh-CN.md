# Nano Banana Dance

[English](README.md) · **简体中文** &nbsp; | &nbsp; [MIT](LICENSE) · [Python 3.10+](requirements.txt) · v0.1.0 实验性预发布

在高速运镜的 2D 动画里逐帧替换角色。Nano Banana Dance 把一个镜头内的连续画面拼成四宫格，交给图像模型一起重绘。每批都沿用上一批的一张成品帧，帮助角色在镜头翻滚、俯冲和透视突变时保持一致。

无需视频生成模型，也无需本地独立显卡。**生图和多模态评审使用外部 API，可能产生费用。** 抽帧、光流、相似度检查与后期合成均在本地 CPU 上完成。

## 示例视频

**左侧为原片，右侧为角色替换成片** · 28 秒 · 21 个镜头 · 1080p · 24 fps

https://github.com/user-attachments/assets/873e0bc9-014e-41d8-90d0-78405ac308d7

留意 00:07 伸手追逐坠落物时的手势，以及 00:12 俯冲时头发和衣摆的变化。

本项目未单独提供原片文件或角色设定图。可以在[镜头表示例](config/shots.example.yaml)查看每个镜头的时间范围和参考视角。

## 相邻批次如何共享一帧

| 四宫格位置 | 第一批 | 第二批 |
| --- | --- | --- |
| 左上 | 原片第 0 帧 | **成品第 3 帧** |
| 右上 | 原片第 1 帧 | 原片第 4 帧 |
| 左下 | 原片第 2 帧 | 原片第 5 帧 |
| 右下 | 原片第 3 帧 | 原片第 6 帧 |

[四宫格模块](src/stage2_grid.py)将四张 16:9 画面拼成一张 2560 × 1440 画布。从第二批开始，左上角作为共享锚点，只将另外三张新画面写入序列。标记为直通的帧跳过生图。

1. **准备素材。** [阶段 0](src/stage0_prep.py) 切分角色六视图，提取音轨，建立 24 fps 时间线和 12 fps 工作序列。
2. **分析镜头。** [阶段 1](src/stage1_meta.py) 用视觉语言模型（VLM）记录机位、角色大小、姿态、道具与光照。不同镜头可以指定不同的参考视角。
3. **生成与质检。** [阶段 3](src/stage3_qc.py) 用结构相似度（SSIM）检查共享锚点。低于 0.78 时跳过本轮 VLM 评审。VLM 检查角色身份、姿态、光照与严重缺陷。同一批次尝试三次仍未通过时，程序选出最佳候选，并保留备选画面供人工复查。
4. **合成输出。** [阶段 4](src/stage4_post.py) 匹配环境光，添加方向性运动模糊，减少闪烁，再通过 FFmpeg 编码。可为指定镜头额外生成中间帧，提升到每秒 24 张不同的画面。

## 快速上手

### 1. 安装与本地检查

在 macOS 或 Linux 终端中运行以下命令。最后的状态检查只读取配置，不调用模型。

```bash
git clone https://github.com/L-A-P-P-L-A-N-D/Nano-Banana-Dance.git
cd Nano-Banana-Dance
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p input
cp config/pipeline.example.yaml config/pipeline.yaml
cp config/shots.example.yaml config/shots.yaml
python pipeline.py status
```

### 2. 准备自己的素材

| 默认路径 | 素材要求 |
| --- | --- |
| `input/source_full_28s.mp4` | 带音轨的源视频。按实际时长修改镜头表。 |
| `input/char_6view_cel.png` | 白底六视图，每行三张。上排依次为正面、左侧、俯视，下排为背面、右侧、仰视。 |

编辑刚复制的[流水线配置](config/pipeline.example.yaml)和[镜头表](config/shots.example.yaml)，调整角色描述、要去除的原角色特征、时间范围、参考视角与镜头提示词。模板中的生图与 VLM 模型 ID 可修改，运行前请确认账号能使用这些模型。

```bash
python pipeline.py stage0
python tools/build_prerotated_views.py --views-dir assets/views
```

第二条命令生成示例镜头需要的俯冲与翻滚参考图。调用付费接口前，建议先检查 `assets/views/` 中切分出的各个视角。

### 3. 启动生成与质检

通过环境变量设置 `GEMINI_API_KEY`，或在 macOS 运行 `python tools/secure_keychain_setup.py` 使用[钥匙串工具](tools/secure_keychain_setup.py)。请勿将密钥写入源码、YAML 或问题反馈。

**下列步骤会把帧和参考图发送给配置的服务商，可能产生费用。** 请只使用有权处理并可交给该服务商的素材。

```bash
python pipeline.py stage1 --all
python pipeline.py run-api
```

小规模试跑时，可将上面的两个子命令分别换成 `stage1 --shot shot_01` 和 `run-api --max-batches 1`。一个批次可能调用多次 API。用 `python pipeline.py status` 查看 `work/state.json` 的断点记录。续跑时沿用原来的素材和设置，切换片源时另用新的工作目录。

默认输出为成片 `output/full_28s_final.mp4`、分屏对比片 `output/full_28s_compare.mp4` 和报告 `output/run_report.md`。运行 `python pipeline.py stage4 --preview` 可在本地合成已经完成的连续片段。

### 4. 可选的 24 fps 作画中割

[中割工具](tools/interpolate_24fps_sakuga.py)将两张成品关键帧放在四宫格左列，右列放入两张双向光流生成的中间位置引导图，再附上下一张关键帧供参考。图像模型重绘右列时会**额外调用生图 API**。

```bash
python tools/interpolate_24fps_sakuga.py --shots shot_10 shot_11 --mode wind_dive --remux-master
```

局部修复与指定帧重绘可参考[帧精修工具](tools/surgical_frame_fix.py)。[工程手册](AGENT.md)介绍了架构与实现约束。

## 实验记录与局限

据项目作者记录，这段 28 秒动画共生成约 205 张四宫格。以下数字来自单次制作，尚待独立端到端复现。

| 项目 | 四宫格数量 | 观察结果 |
| --- | ---: | --- |
| 12 fps 基础换人 | 141 | 96 个有效批次，约 78% 首次通过 |
| 选定镜头的 24 fps 作画中割 | 53 | 其中 48 张双锚点中割图首次通过 |
| 局部精修 | 11 | 包含姿态与连续性修正 |

角色外观仍可能漂移，手部、道具和轮廓也可能变形。建议逐帧检查分屏对比片中的切镜与高速旋转片段，并按镜头调整提示词、参考视角和质检阈值。

欢迎反馈与独立复现。请附上镜头编号、模型 ID、配置和实际结果，移除私人路径、凭据和无权分享的素材。

## 许可

代码采用 [MIT 许可证](LICENSE)。请自行准备有权使用的素材。
