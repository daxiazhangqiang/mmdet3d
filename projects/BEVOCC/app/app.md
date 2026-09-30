# projects/BEVOCC/app —— 端侧/实时推理脚本说明

> 本目录是 BEVOCC/seg 的**部署与联调**入口：把训练好的多任务模型（静态 seg / 动态 seg /
> BEV OCC 三头）接到「宿主机相机实时流」或「离线视频」上跑，用于现场标定与效果验证。
>
> 目录内共 3 个脚本，分工如下：

| 脚本 | 类别 | 一句话功能 |
|---|---|---|
| `calib_capture_checkerboard.py` | 标定（采集） | 从宿主机 ROI 视频流里**自动挑出高质量棋盘格帧**，供求解相机内外参 |
| `infer_onnx_bevocc_realtime.py` | 推理（ONNX） | 加载导出的 **ONNX** 模型，对实时流 / 离线 mp4 / 单图做推理并可视化、录制 |
| `infer_torch_video_realtime.py` | 推理（torch） | 加载 **config + checkpoint** 的 torch 模型，做与 ONNX 版一致的推理，另带输出后处理 |

```mermaid
graph LR
    S["Windows 宿主机<br/>camera_stream_server.py<br/>:9999 JPEG over TCP"] --> C["calib_capture_checkerboard.py<br/>（只采集，不求解）"]
    C --> F["calib_frames/calib_000.jpg ..."]
    F --> SOLVE["tools/post_process_for_onnx/calib_camera.py<br/>（求解内参/外参）"]
    SOLVE --> NPZ["calib.npz<br/>onnx_input.json"]
    S --> O["infer_onnx_bevocc_realtime.py"]
    S --> T["infer_torch_video_realtime.py"]
    NPZ --> O
    NPZ --> T
    V["离线 raw_*.mp4"] --> O
    V --> T
    O --> R["bevocc_videos/*.mp4<br/>+ 3 个实时预览窗口"]
    T --> R
```

---

## 0. 三个脚本的公共依赖

| 依赖 | 路径 | 作用 |
|---|---|---|
| 取流服务端 | `tools/post_process_for_onnx/camera_stream_server.py` | **跑在 Windows 宿主机**，把相机 JPEG 帧经 TCP 推送（默认端口 `9999`） |
| 内参 | `tools/post_process_for_onnx/calib.npz` | `K`(3×3) / `dist` / `native`(采集分辨率)，供去畸变 |
| 外参 | `tools/post_process_for_onnx/onnx_input.json` | `img2lidar`(4×4)，BEV 头 3D 位置编码用 |
| 类名/调色板 | 定义在 `infer_onnx_bevocc_realtime.py` | **单一数据源**；torch 脚本用 `importlib` 直接复用，保证两套推理上色一致 |
| 标定求解 | `tools/post_process_for_onnx/calib_camera.py` | 由采集帧解出上面的 `calib.npz` / `onnx_input.json`；另见 `camera_calib.md` |

**取流协议**（两个推理脚本与采集脚本各自实现，等价）：
4 字节大端长度头 + JPEG 数据 → `cv2.imdecode`。宿主机缺少默认网关时用 `ip route show default`
自动探测宿主 IP（`get_windows_host()`），失败回退 `localhost`。

**统一预处理链**（三脚本一致，与训练口径对齐）：

```
640×384 BGR 帧（去畸变前）
  → (可选) 去畸变 cv2.remap(calib.npz 预计算映射)
  → BGR→RGB
  → (RGB − mean) / std        mean=[123.675,116.28,103.53]  std=[58.395,57.12,57.375]
  → (1,3,384,640) float32
```

三个脚本都对 `SIGINT` 做了优雅退出（收到 Ctrl-C 后跳出主循环、释放 `VideoWriter`）。

---

## 1. `calib_capture_checkerboard.py` —— 相机标定的「采集」环节（173 行）

### 主要功能

连接宿主机 ROI 视频流，**实时检测棋盘格并自动筛选出适合标定的帧**，只负责采集；
真正的内参求解在 `calib_camera.py` 里做。

**为什么直接在 ROI（640×384）上标定**：宿主机已经把 1280×720 裁成喂给 ONNX 的
`[640,384]` ROI。在 ROI 上标定可让 `K_canvas == K`（缩放系数 s=1），省掉
native→640×384 的内参换算。

**支持两种摆法**：固定棋盘格 + 手持相机移动；或固定相机 + 移动棋盘格。

### 自动存图判据（必须同时满足）

| 判据 | 参数 | 默认 | 说明 |
|---|---|---|---|
| 检测到棋盘格 | `--nx` / `--ny` | `9` / `6` | 内角点数（每行/每列） |
| 姿态已稳定 | `--still-tol` / `--still-frames` | `3.0` px / `4` 帧 | 连续 N 帧板中心漂移 ≤ tol → 视为手持静止，避免运动模糊 |
| 图像够清晰 | `--sharp-min` | `40.0` | 棋盘格包围盒内 Laplacian 方差 |
| 与上一张姿势差异够大 | `--min-move` | `25.0` px | 板中心位移阈值，避免重复姿势 |

抗干扰处理：`CLAHE` 增强后再检测（对偏软/JPEG 压缩帧更稳）、`cornerSubPix` 亚像素精化。

### 用法

```bash
# Windows 宿主机（另开）：
python tools/post_process_for_onnx/camera_stream_server.py --roi 640,360,640,384
# WSL / Linux：
python projects/BEVOCC/app/calib_capture_checkerboard.py --out calib_frames
```

采集窗口会在画面上实时显示状态，按提示操作：

| 显示 | 含义 |
|---|---|
| `NO BOARD` | 未检测到棋盘格 |
| `MOVE TO NEXT POSE` | 与上一张太近，换个角度/距离 |
| `BLURRY … HOLD STILL` | 太糊，拿稳 |
| `MOVING - HOLD STILL...` | 还在动，保持静止约 0.5 s |
| `SAVED n/target` | 已保存第 n 张（绿色闪烁） |

拍摄建议（脚本窗口内也有 ASCII 提示）：**缓慢**移到目标姿势 → **静止约 0.5 s** 等自动保存 →
换下一个姿势；上下左右倾斜 30~45°、改变远近、让棋盘格也能出现在画面**四角**；
保持棋盘格平整且占画面 ≥ 约 40%。`q` / `ESC` 退出。

### 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--host` | 自动探测 | 宿主机 IP |
| `--port` | `9999` | 取流端口 |
| `--out` | `calib_frames` | 保存目录 |
| `--nx` / `--ny` | `9` / `6` | 棋盘格内角点数 |
| `--target` | `20` | 目标张数，达到即结束 |
| `--min-move` | `25.0` | 与上一张的最小位移(px) |
| `--sharp-min` | `40.0` | 最低清晰度（Laplacian 方差） |
| `--still-tol` | `3.0` | 稳定判定：中心漂移(px/帧) |
| `--still-frames` | `4` | 稳定判定：连续帧数 |

### 产物

`--out` 目录下 `calib_000.jpg`、`calib_001.jpg` …（**原始 BGR 帧，未去畸变、未裁剪**）。

### 后续步骤（本脚本之外）

```bash
python tools/post_process_for_onnx/calib_camera.py intrinsics \
    --images ./calib_frames --nx 9 --ny 6 --square <格子边长mm> \
    --native 640 384 --out calib.npz
python tools/post_process_for_onnx/calib_camera.py onnx-input \
    --npz calib.npz --pitch <俯仰角> --z <相机离地高度> --frame <实拍图>
```
> ⚠️ `--native` 要与采集时的分辨率一致。本脚本是在 **640×384 ROI** 上采集的，
> 所以应传 `--native 640 384`（这样 `K_canvas == K`，s=1）；若你改用 native 分辨率采集，
> 则按实际传（例如 `1920 1080`）。第二步 `onnx-input` 会在实拍图上画 1 m 网格投影做校验，
> **这一步是关键**，务必确认网格压在地面/墙根上。

---

## 2. `infer_onnx_bevocc_realtime.py` —— ONNX 模型实时/离线推理（444 行）

### 主要功能

用 `onnxruntime` 加载导出的 BEVOCC/seg ONNX，对**宿主机实时流 / 离线 mp4 / 单张图**推理，
同步做三路可视化预览并把结果录成 mp4。

### 模型输入 / 输出

| 输入 | 形状 | 来源 |
|---|---|---|
| `input` | `(1,3,384,640)` float32 | `(RGB−mean)/std`（已做 BGR→RGB） |
| `img2lidar` | `(1,1,4,4)` float32 | `onnx_input.json` |

| 输出 | 形状 | 说明 |
|---|---|---|
| `static_seg_out` | `(1,11,96,160)` | 静态语义分割（1/4 分辨率） |
| `dynamic_seg_out` | `(1,4,96,160)` | 动态分割：0=背景,1=person,2=cat,3=dog |
| `bev_occ_out` | `(1,11,64,64)` | BEV 2D OCC（含 unknown） |

> 推理 provider 固定为 **`CPUExecutionProvider`**（该脚本面向“宿主机/笔记本无 GPU”场景）。

### 三种运行模式

| 模式 | 触发 | 行为 |
|---|---|---|
| **实时流**（默认） | 不传 `--video` / `--image` | 连宿主机取流；**额外**录一路 `raw_*.mp4`（去畸变前原画）供离线回放 |
| **离线回放** | `--video raw_xxx.mp4` | 回放已录 `raw` 视频，**预处理与实拍完全一致**，只换 `--onnx` 即可做多版本模型 A/B |
| **单图调试** | `--image xxx.jpg` | 处理一张图，另存 `check_static_over_*.jpg` / `check_bev_over_*.jpg`，不连流 |

> 录 / 回放请使用**相同的 `--no-undistort` 设置**，否则像素级不可比。

### 可视化

- 静态分割：argmax 后 `nearest` 放大回 640×384 再上色，并以 **α=0.55** 半透明叠加到原图。
- 动态分割：同理，但**背景类(0)不叠加**（`skip_class=0`），避免整图被糊。
- BEV：64×64 上色后放大到 384×384 单独成片，同时以**右下角 PIP**（默认 224px，α=0.7）叠加回相机帧。
- 三个实时预览窗口横排：`BEVOCC static overlay` / `BEVOCC dynamic overlay` / `BEVOCC BEV occ`，
  `q` / `ESC` 退出。

### 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--onnx` | `work_dirs/bevocc_seg_baseline/epoch_10_dyncalib.onnx` | ONNX 模型 |
| `--calib` | `tools/post_process_for_onnx/calib.npz` | 去畸变映射来源 |
| `--img2lidar` | `tools/post_process_for_onnx/onnx_input.json` | 外参 |
| `--image` / `--video` | – | 单图 / 离线回放（**互斥**） |
| `--out-dir` | `bevocc_videos` | 输出目录 |
| `--limit` | `0` | 最多处理帧数，0=不限 |
| `--out-fps` | `15.0` | 录制帧率 |
| `--no-display` | 关 | 不弹预览窗口（无头/批处理） |
| `--no-undistort` | 关 | 跳过去畸变 |
| `--bev-pip-size` | `224` | BEV PIP 边长 |
| `--host` / `--port` | 自动 / `9999` | 宿主机取流 |

### 产物（`--out-dir`，同一时间戳 `{ts}`）

| 文件 | 尺寸 | 何时生成 |
|---|---|---|
| `raw_{ts}.mp4` | 640×384 | **仅实时流模式**（原始相机帧，供离线回放） |
| `static_overlay_{ts}.mp4` / `static_seg_{ts}.mp4` | 640×384 | 总是 |
| `dynamic_overlay_{ts}.mp4` / `dynamic_seg_{ts}.mp4` | 640×384 | 总是 |
| `bevocc_overlay_{ts}.mp4` / `bevocc_{ts}.mp4` | 640×384 / 384×384 | 总是 |
| `check_static_over_{ts}.jpg` / `check_bev_over_{ts}.jpg` | – | 仅 `--image` 模式 |

### 用法

```bash
# 实时流（自动多存一路 raw 原画）
python projects/BEVOCC/app/infer_onnx_bevocc_realtime.py \
    --onnx work_dirs/bevocc_seg_baseline/epoch_10_dyncalib.onnx \
    --calib tools/post_process_for_onnx/calib.npz \
    --img2lidar tools/post_process_for_onnx/onnx_input.json \
    --out-dir ./bevocc_videos

# 离线回放，对比另一版模型（无需现场）
python projects/BEVOCC/app/infer_onnx_bevocc_realtime.py \
    --video bevocc_videos/raw_20260903_123456.mp4 \
    --onnx <另一版本.onnx> --out-dir ./bevocc_videos_v2

# 单图调试
python projects/BEVOCC/app/infer_onnx_bevocc_realtime.py \
    --image some_640x384.jpg --no-display --limit 1
```

---

## 3. `infer_torch_video_realtime.py` —— torch 模型实时/离线推理（468 行）

### 主要功能

与 ONNX 版**等价的预处理与可视化**，但直接用 `config + checkpoint` 构建 torch
`MultiHeadDetector` 推理 —— 免去 ONNX 导出，方便训练后立刻上机验证。
同样支持「宿主机实时流」与「离线 mp4」两种输入。

### 与 ONNX 版的关键差异

| 维度 | ONNX 版 | torch 版 |
|---|---|---|
| 模型来源 | `--onnx` 导出文件 | **位置参数** `CONFIG CHECKPOINT`（顺序固定、必填） |
| 推理设备 | 固定 CPU | `--device`（默认 `cpu`，可 `cuda`） |
| 录制默认 | **总是**写 7 路视频 | **默认不写**，加 `--save` 才写 |
| 输出后处理 | 无 | `--post` 开关（见下） |
| 头数假设 | 固定 2 个 seg 输出 + 1 个 BEV | **自动探测**：`len(seg_heads)` / `bev_heads`，`has_dynamic = len(seg_heads) >= 2`（1 个 seg 头也能跑） |
| 录制上限 | 无 | `--max-save-frames`（默认 54000 ≈ 1 h @15 fps，0=不限） |

**头驱动方式**（脚本按属性自动分派）：

```python
feats = list(model.extract_feat(x))
for h in model.bbox_heads:
    if hasattr(h, 'bev_level'):      # BEV 头
        bev = h.forward(feats, img_metas)['bev_occ_preds']
    else:                            # seg 头（静态/动态）
        segs.append(h.forward(feats)['seg_preds'])
```

BEV 头的 3D 位置编码需要 `img_metas`：由 `onnx_input.json` 的 `img2lidar` 取逆得到
`lidar2img`，并固定 `pad_shape=(384,640)`、`img_shape=[(384,640)]`，与 `export_onnx` 的
固定标定语义一致。

### 输出后处理（`--post`，默认**关**）

默认只输出原始 `argmax`。加 `--post` 后以下两项**同时**生效：

| 处理 | 参数 | 默认 | 说明 |
|---|---|---|---|
| 低置信置灰 | `--min-conf` | `0.5` | **static 头** softmax 最大概率 < 阈值 → 记为 `255`，上色时映射到 `unknown` 灰（调色板第 11 号） |
| 碎片剔除 | `--frag-k` / `--frag-min-area` | `5` / `24` | `clean_frag_map`：逐类剔除面积 < `min_area` 的小连通域，再用 k×k 邻域**多数类**回填；`255` 视为 ignore（不参与计数、不会被回填） |

dynamic 头在 `--post` 时只走 `clean_frag`（不做 min-conf 置灰）。

### 可视化 / 产物

与 ONNX 版一致：静态 α=0.55 叠加、动态跳过背景类、BEV 单独 384×384 + 右下 PIP；
三窗口横排预览，`q`/`ESC` 退出。

`--save` 时写入（与 ONNX 版同名同尺寸，便于两套结果对照）：
`raw` / `static_overlay` / `static_seg` / `dynamic_overlay` / `dynamic_seg` /
`bevocc_overlay` / `bevocc`（各带统一时间戳 `{ts}.mp4`）。
达到 `--max-save-frames` 上限后**停止录视频，推理与预览继续**。

### 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `CONFIG CHECKPOINT` | – | **位置参数**，顺序固定、必填 |
| `--video` | – | 离线 mp4；不传则连实时流 |
| `--device` | `cpu` | `cpu` / `cuda` |
| `--save` | 关 | 是否录制视频 |
| `--max-save-frames` | `54000` | 单次录制上限，0=不限 |
| `--post` | 关 | 开启全部输出后处理 |
| `--frag-k` / `--frag-min-area` | `5` / `24` | 碎片剔除参数 |
| `--min-conf` | `0.5` | 低置信置灰阈值 |
| `--out-dir` | `bevocc_videos` | 输出目录 |
| `--out-fps` | `15.0` | 录制帧率 |
| `--limit` | `0` | 最多处理帧数 |
| `--no-display` / `--no-undistort` | 关 | 不弹窗 / 跳过去畸变 |
| `--bev-pip-size` | `224` | BEV PIP 边长 |
| `--calib` / `--img2lidar` | 同 ONNX 版 | 去畸变 / 外参 |
| `--host` / `--port` | 自动 / `9999` | 宿主机取流 |

### 用法

```bash
# 实时流（默认不录；加 --save 才录 raw + 6 路）
python projects/BEVOCC/app/infer_torch_video_realtime.py \
    projects/BEVOCC/configs/bevocc_seg_sepheads_b32_24e_dataext_aspp.py \
    work_dirs/bevocc_seg_sepheads_b32_24e_dataext_aspp/epoch_24.pth

# 离线 mp4 + 录视频 + 开后处理
python projects/BEVOCC/app/infer_torch_video_realtime.py \
    <config.py> <ckpt.pth> \
    --video bevocc_videos/raw_20260904_151309.mp4 \
    --save --post --out-dir ./bevocc_videos_post
```

---

## 4. 怎么选 / 典型工作流

1. **首次上机**：`calib_capture_checkerboard.py` 采 20 张 → `calib_camera.py intrinsics`
   解 `calib.npz` → `calib_camera.py onnx-input` 生成 `onnx_input.json` 并**看投影校验图**。
2. **验证训练效果（推荐用 torch 版）**：直接 `config + epoch_*.pth`，不用导出，改一个
   checkpoint 就能看一版效果。
3. **验证部署形态（ONNX/RKNN 前的对拍）**：导出 ONNX 后用 ONNX 版跑，与 torch 版结果对照；
   若两者一致，说明导出无损。
4. **多版本 A/B**：ONNX 版实时流会存 `raw_*.mp4`，之后用 `--video` 离线回放同一段原画、
   只换 `--onnx`，保证像素级可比（注意录/回放的 `--no-undistort` 要一致）。

---

## 5. 已知注意点

1. **静态类名/调色板是 11 类版本（含 `hanging`）**：
   `infer_onnx_bevocc_realtime.py` 里 `STATIC_NAMES` / `STATIC_PALETTE_RGB` 有 11 项，
   `static_seg_out` 也按 `(1,11,96,160)` 解析；而当前训练配置是
   `num_static_classes=10`（`hanging` 已并入 `others`）。**若用 10 类模型推理，需同步修改
   这里（以及 `infer_onnx_bevocc_realtime.py` 里 BEV/动态之外的静态部分）**，否则上色会错位。
   （动态 4 类、BEV 11 类与当前训练一致。）
2. **torch 版 `--post` 的 `clean_frag_map` 里 `num_classes=11` 是写死的**（静态头按 11 类处理），
   换 10 类模型时同样要一并改。
3. **去畸变开关必须录/回放一致**：`--no-undistort` 是像素级对齐的前提。
4. **`--image` 与 `--video` 互斥**（ONNX 版会直接报错退出）。
5. ONNX 版**没有** `--save` 开关，一旦运行就会写 7 路 mp4；只想看效果不落盘时用
   torch 版（默认不录）或 ONNX 版 `--no-display` 配合外部清理。
6. 两个推理脚本都靠 `ip route show default` 猜宿主 IP，多网卡/容器环境请显式 `--host`。
