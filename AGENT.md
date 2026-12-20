# Nano Banana Dance — 二次元动画逐帧角色替换与单画布 24fps 作画中割工程执行手册

> 本文件面向 AI 编程代理（Antigravity / Claude Code / Cursor / Codex）与人类开发者，定义了**零视频生成模型、零本地独立显卡（Pure CPU）**条件下，将高清 2D 日系动画原片逐帧替换为自定义角色、并按需升级至原生 `24fps`（一拍一）流体作画的完整工程规范。

---

## 1. 任务目标与绝对技术红线

### 1.1 核心目标
将 2D 日系动画高清原片（`input/source_full_28s.mp4`）中的原主角，按镜头配置表逐帧替换为目标角色六视图设定图（`input/char_6view_cel.png`），同步擦除原画面中的演职员表（Staff Credits）与底部字幕，输出 `1920×1080`、`24fps`、音画严格对齐的高清成片（`output/full_28s_final.mp4`）以及带实时帧号 HUD 的左右分屏验收对比片（`output/full_28s_compare.mp4`）。

### 1.2 绝对红线（MUST FOLLOW）
1. **严禁使用任何视频生成模型（Zero Video-Gen Models）**：
   - 禁止调用任何 I2V / V2V 视频生成模型（如 Seedance、Sora、Runway、Kling 等）。
   - 必须 **100%** 通过「**2D 图像生成模型（`2×2` 无缝四宫格滑动窗口） + 多模态 VLM 布局/质检 + 本地纯 CPU 动画摄影后期合成**」完成。
2. **零本地 GPU 约束（Zero Local GPU）**：
   - 本地环境假定无独立显卡（无 CUDA），禁止引入本地 SAM2、本地 RIFE、本地 Real-ESRGAN 等依赖本地 GPU 的重型推理库。
   - 本地仅允许运行纯 CPU 栈：`Python + FFmpeg + OpenCV (DISOpticalFlow) + Pillow + NumPy + scikit-image`。
3. **配置驱动与断点续跑架构（Config-Driven & Resumable）**：
   - 严禁为单个镜头硬编码一次性流程。所有镜头起止时间、无人物单帧直通（`passthrough_frames`）、局部参考视角路由（`ref_views`）、摄影后期参数均由 `config/shots.yaml` 驱动。
   - 全流程状态持久化于 `work/state.json`（原子写入 `.tmp` + `os.replace`），任意时刻中断（如 API 配额耗尽或网络波动）后重跑可精确从下一个未完成批次恢复，并随时支持输出增量延长预览片。
4. **去字容错与画面自然融合策略**：
   - 原片四角演职员表与底部字幕交由生图模型在换人时同步无痕擦除（无人物直通帧则由 Stage 0 本地自适应笔画掩膜 `cv2.inpaint` 擦除）。
   - **明确容错规则**：接受原文字覆盖处的背景云雾/天空存在轻微柔化或涂抹，**严禁**因擦字处背景纹理微弱柔化而在质检阶段打回重绘，避免无意义消耗生图配额。
5. **零密钥泄露安全红线（Zero Secret Leakage）**：
   - 严禁在任何代码、YAML 配置、日志、异常报错或 Git 记录中硬编码或打印 API Key。
   - 密钥仅允许通过环境变量（如 `GEMINI_API_KEY`）或系统钥匙串（macOS Keychain）在内存中读取，且所有 HTTP 异常捕获必须执行 `err.replace(key, "[REDACTED]")` 脱敏。

---

## 2. 五阶段核心流水线架构（Stage 0 ~ Stage 4）

### Stage 0：环境初始化、六视图自动切分与母带标准化 (`src/stage0_prep.py`)
- **六视图连通域隔离切分**：通过自适应形态学膨胀 + `cv2.connectedComponentsWithStats` 自动从 `char_6view_cel.png` 中无串扰分离出 `ref_front.png`、`ref_back.png`、`ref_side_left.png`、`ref_side_right.png`、`ref_top.png`、`ref_bottom.png` 六张纯净白底局部参考图。
- **黑边检测与 `24fps` / `12fps` 双轨抽帧**：自动检测原片有效画幅（剔除 Letterbox/Pillarbox 黑边），Lanczos 标准化至 `1920×1080` 并统一重采样至 `24fps` 母带（解决 `30fps` 源视频与 `24fps` 动画时间轴错位问题），再按步长 `stride=2` 抽取 `12fps`（一拍二）工作帧与全片 AAC 音轨。
- **无人物帧零成本直通（Passthrough）**：对 `mode: "passthrough"` 纯空镜或 `passthrough_frames: [...]` 无人物单帧直接直通并自动擦除角落字幕，跳过生图调用以节省配额并保留 100% 原画画质。

### Stage 1：VLM 逐帧布局与微表情元数据提取 (`src/stage1_meta.py`)
- 提取每帧的 `camera_angle`、`character_scale`、`pose_and_prop`、`fog_and_lighting`、`has_overlay_text`，落盘为 `work/shots/<shot_id>/meta.json`。
- 支持按帧单独指定 `ref_view`（批次级视角隔离），防止同一镜头内视角剧烈切换（如先正面冲镜、后侧倾回旋）时参考图互相污染。

### Stage 2：`2×2` 无缝四宫格滑动窗口生图引擎 (`src/stage2_grid.py`)
- **画布规格**：`2560×1440`（4 个 `1280×720` 标准 `16:9` 面板无缝拼接，**零边框、零分割线、零文字标注**），生图输出后用 Lanczos4 切分还原回 `1920×1080`。
- **时序锚点锁定（Sliding-Window Anchor Lock）**：
  - `Batch 1`：`[orig_0, orig_1, orig_2, orig_3]` → 一次性确立本镜头画风、线稿粗细与色彩基调，产出 4 帧。
  - `Batch k (k >= 2)`：`[gen_{prev_last} (左上锁定锚点), orig_i, orig_{i+1}, orig_{i+2}]` → 左上角放入上一批已通过质检的最后一帧成品，强制模型保持左上角像素级不变，并在右上、左下、右下三个象限延续同一套线稿、阴影色温与微表情过渡，每批推进 3 帧。

### Stage 3：双门禁自动质检与 3 次重试熔断器 (`src/stage3_qc.py`)
- **Gate 1（本地 CPU 零成本锚点校验）**：对 `Batch >= 2` 计算输出四宫格左上象限与输入锚点帧的 `SSIM`（默认阈值 `>= 0.78`）。若模型擅自重绘或漂移了左上锚点，**零 VLM 成本**直接拦截并附带修正指令重摇。
- **Gate 2（多模态 VLM 语义质检）**：对比 `[原片四宫格, 生成四宫格, 角色六视图]`，从角色还原度（`identity_score >= 7`）、姿态与法杖/道具三维朝向（`pose_alignment_score >= 7`）、环境光融合度（`lighting_integration_score` 参与综合评分）及致命缺陷列表（如原角色帽子/扫帚残留、关键剧情道具丢失、法杖三维方向错误 `wrong_staff_orientation`）综合判定。
- **3 次重试熔断保护（Circuit Breaker）**：同一批次最多生成 `max_retries=3` 次；若第 3 次仍未完美达标，自动按 `(gate1_passed, composite_score, anchor_ssim)` 选出最优候选帧落盘并备份全部候选至 `manual_fix/`，确保长流水线永不死锁。

### Stage 4：纯 CPU「动画摄影部」后期合成与零临时磁盘管道压制 (`src/stage4_post.py`)
1. **避字掩膜低频环境光与云雾融合（Ambient & Mist Envelope Alignment）**：在剔除原字幕/演职员表干扰区后，提取原片大半径高斯低频色温包络与云雾浓度场，将角色白灰风衣/发色自然沉入夜景靛蓝、海岸青光或浓雾半透明遮挡中，彻底消除“亮白贴纸感”。
2. **CPU 稠密光流方向性运动模糊（`cv2.DISOpticalFlow`）**：利用相邻 `orig_24fps` 原片帧计算半分辨率稠密光流场，沿真实高速运动矢量施加 7-tap 方向性动态模糊（自动过滤 `<3.5px` 微抖动并限制最大模糊半径 `14px`，保护赛璐珞线稿不发糊）。
3. **镜头内时域去闪烁（Temporal Deflicker）+ 2010s TV 动画高光柔光（Screen Bloom）+ 胶片微噪点（Film Grain）**。
4. **零临时磁盘 FFmpeg `rawvideo bgr24` 管道直压**：直接通过内存 `stdin` 管道将 `1920×1080` BGR 帧流式喂给 `libx264 (CRF 16)`，无需在 `$TMPDIR` 落盘数 GB 临时 PNG 序列，在剩余磁盘空间 `<5 GB` 的环境下依然稳定合成全片与分屏对比片。

---

## 3. 二期进阶架构：3D 预旋转视角消除先验偏置 & 双锚点单画布原生 `24fps` 作画中割

在极速俯冲、高空螺旋滚转与特写手部追逐等高难度作画镜头中，可使用 `tools/` 下的进阶工具：

### 3.1 预旋转 3D 参考图技术 (`tools/build_prerotated_views.py`)
- **痛点**：标准六视图中角色均为“头朝上直立”或“水平横向骑乘”，当原片出现**头朝下垂直扎向海面**或**沿法杖轴线纯背影顺时针螺旋升空**时，2D 生图模型极易受正立参考图的强先验误导，画成“横坐在一根水平长棍上”。
- **解法**：在喂入模型前，用纯 CPU 极坐标与仿射变换预先构建物理朝向一致的参考图：
  - `ref_back_inverted_dive.png`（180° 倒置头朝下背影俯冲视角）
  - `ref_top_vertical_down.png`（竖直朝下 Z 轴透视俯冲视角）
  - `ref_staff_axis_roll.png`（以大腿内侧法杖轴心为刚性旋转轴的 `0° → 30° → 60° → 95° → 130°` 单调顺时针纯背影滚转序列 + 头发与衣摆逆时针旋转滞后惯性弧线）。

### 3.2 双锚点单画布 `2×2` 原生 `24fps`（一拍一）作画中割 (`tools/interpolate_24fps_sakuga.py`)
- **原理**：在已完成质检的 `12fps` 关键帧序列 `K_0, K_1, K_2, ...` 之间，先用双向 `DISOpticalFlow` 合成 50% 运动中位引导图 `M_{01}, M_{12}`，再拼入**同一张 `2×2` 画布**：
  - `左上 (TL) = 锁定已通过质检的关键帧 K_0`
  - `右上 (TR) = 待重绘的 24fps 奇数过渡帧 G_1 (以 M_{01} 引导位置)`
  - `左下 (BL) = 锁定已通过质检的关键帧 K_1`
  - `右下 (BR) = 待重绘的 24fps 奇数过渡帧 G_3 (以 M_{12} 引导位置)`
  - 同时挂载 `K_2` 作为下一锚点参考图！
- **优势**：模型在同一张 `2K` 画布上同时看见前后两个已锁定的成品锚点，不仅能以 **接近 100% 的一次通过率（零废片）** 画出线条锐利的纯正赛璐珞中割帧（彻底消除传统光流插帧的果冻伪影与重影），还能自然加入**高速气流吹拂衣摆高频抖动（Wind-Flow Cloth Breakup）**与五指微动作张力。
