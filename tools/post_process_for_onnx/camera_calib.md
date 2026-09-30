# 相机参数标定
## 阶段1 确定背景信息（已更新到当前方案）
### 环境
- 本机：WSL Ubuntu；宿主：Windows。宿主把摄像头 **720p(1280x720) 视频流**编码成 JPEG，
  通过 **TCP :9999** 推给 WSL（帧格式 = 4 字节大端长度 + JPEG 数据）。
- 宿主脚本：`tools/post_process_for_onnx/camera_stream_server.py`（在 Windows 侧运行）。WSL 端拿到的一直是 **[H,W]=[384,640]**（即 640x384）的帧。

### Windows 相机裁剪/缩放方案（旧 vs 当前）
- 【旧·中心硬抠（已弃用）】执行 `--roi 640,360,640,384`：从 720x1280 图像中心直接抠出
  [H,W]=[384,640]，**无缩放**（fx/fy 不变，但主点平移）。
  缺点：裁掉上下各 168px → **画面底部近处目标被滤掉**；FOV 被压缩到约 36°H×22°V。
- 【新·保底部等比例（当前，roi_vfrac=1 默认）】宿主脚本改为 `bottom_keep_equal_scale`：
  从源里取“高 = 720×roi_vfrac（**底部对齐**，默认 1.0=全高保留）× 宽 = 高×(640/384)”的
  中央区域（720p 下默认 1200x720，**只裁左右各 40px**），再**等比例缩放**到 [640,384]。
  - 竖直一行不裁 → 底部近处目标保留；vfrac=1 时 FOV≈**62.5°H × 39.8°V**；
  - vfrac<1 → 丢顶部、视野更偏近处（要水平 FOV≥50° 需 vfrac≳0.77）。

### WSL 端读流与可视化
- 读流/预览脚本：`projects/BEVOCC/app/infer_onnx_bevocc_realtime.py`（TCP 收帧 +
  `cv2.imshow` 预览）。
- GUI 显示：依赖 WSLg（`DISPLAY=:0` / `WAYLAND_DISPLAY=wayland-0`），窗口渲染在
  **Windows 桌面**上；窗口内文字一律用 **ASCII/英文**，避免字体兼容问题。
  按键 `q`/`ESC`/`Ctrl+C` 退出；无头自测用 `--no-display --limit N`。
- 已确认：可连 `172.21.0.1:9999`，稳定收到 **640x384** 实时帧，画面为真实相机内容。

## 阶段2 相机标定（前置：获取 ONNX 第二个输入 img2lidar）

### 目标
产出两个文件：
- 内参：`tools/post_process_for_onnx/calib.npz`（K/dist/native/rms）
- 外参：由 PnP 视觉解出的 `T_cam2ego` → 最终换算 ONNX 输入 `img2lidar (1,1,4,4)`

约定：内参直接标在**当前 640x384 画面**上（即 `K_canvas = K`，缩放 s=1，无需再换算）。

### 2.1 采集棋盘格帧（工具：`projects/BEVOCC/app/calib_capture_checkerboard.py`）
- 打印棋盘格：`projects/BEVOCC/app/calib_board_9x6.png`（内角 9x6；A4 打印实测每格≈26mm）。
- 关自动对焦，棋盘固定/手持相机都行；每姿态**稳住 ~0.5s**，工具只在“静止 + 清晰 +
  与上张不同”时自动存 1 张，存满 20 张自动停。
- 采集要点：近(占画面 40-70%)/远、左右偏 30-45°、上下俯仰、让棋盘到画面四角。
- 运行（Windows 先起 `camera_stream_server.py`）：
  ```bash
  python projects/BEVOCC/app/calib_capture_checkerboard.py \
      --host 172.21.0.1 --port 9999 --out tools/post_process_for_onnx/calib_frames --target 20
  ```
  已采集帧保存在 `tools/post_process_for_onnx/calib_frames/`（20 张，640x384）。

### 2.2 标内参（工具：`tools/post_process_for_onnx/calib_camera.py intrinsics`）
```bash
python tools/post_process_for_onnx/calib_camera.py intrinsics \
    --images tools/post_process_for_onnx/calib_frames \
    --nx 9 --ny 6 --square 25 --native 640 384 \
    --out tools/post_process_for_onnx/calib.npz
```
- 直接对 640x384 帧标定 → `K_canvas = K`（s=1）。
- `square` 只需 >0（内参标定不依赖真实 mm，像素几何即可）。
- 判据：重投影误差 rms 越小越好（<0.5px 优；720p 降采样到 640x384 时 ~0.6px 可接受）。
- 当前结果（2026-09 新方案重标）：rms≈0.63px；
  `K ≈ fx523.6 fy526.4 cx329.3 cy192.4`；`dist≈[-0.080,-0.393,0.002,-0.000,0.048]`；
  对应 FOV ≈ 62.9°H × 40.1°V。

### 2.3 外参（视觉 PnP，已完成 ✅）
方法：棋盘平铺 ego 地面(z=0)，量 1 个内角点 ego(x,y) + 已知格长/朝向（方式B）或
量 3 相邻角点（方式A）→ solvePnP 解含 roll/pitch/yaw 的 6DOF。
要点：
- **高清检测**：宿主推 `--canvas 1200x720`，在 1200x720 上检角点更稳，再把角点
  ×(640/1200) 映射回 640x384 画布，用 `calib.npz` 的 K 做 PnP
  （`T_cam2ego_from_pnp(..., corners_canvas=...)`）。
- **本棋盘（打印 A4 9x6，内角 26mm）物理朝向：9 格长边沿 ego-Y、6 格短边沿 ego-X**
  → 用 **board_yaw=90**（ex=+Y 一列、ey=-X 一行）。朝向设错会整体对不上，
  单点自由解还会靠"换扫描+镜像"硬凑出低残差 → 务必多位置交叉验证。
- 消歧先验：相机在地面之上 + ego 原点设在相机正下方 → 取水平距原点近的解。
- **经验教训（2026-09 重标）**：棋盘太远/掠射角太陡（纵向每格仅 ~7px）会让 pitch 病态；
  0.6x~0.7x 高度自由解与卷尺实测(0.69/0.72)差 6~9cm —— 卷尺常量到外壳顶而非光心，
  几何解更可信；本次最终**采用方案B**：取最近位姿(0.92m, 残差0.20px)的 roll/pitch/yaw
  + 高度用实测 0.69m。
实测结果（2026-09 重标，最终 = 方案B）：
- 采用位姿：棋盘平铺 at origin=(0.92, 0.11)m（相机左前），square=26mm，board_yaw=90°；
  PnP 重投影 0.20px（多位置自由解 0.13/1.14/0.42px，几何高度 0.60~0.66 一致）。
- T_cam2ego（z 取 0.69）：相机位姿 ≈ (x,y,z)=(-0.025,0.041,**0.69**)m；
  roll≈0.1°、pitch≈20.3°(下视)、yaw≈0.5°。
- 验证：三位置联合交叉 9 沿 Y/6 沿 X 后残差均 <1.2px；网格校验压地面（grid_A_geom /
  grid_B_tap069 对比后用户选 B）。多位置帧存档：`tools/post_process_for_onnx/poses/`
  （board_pose{1..3}_*.png + origins.json + joint_grid_check.png）。
产物：`tools/post_process_for_onnx/onnx_input.json`（img2lidar + T_cam2ego + K；
动态标定，更新后实时/ONNX 推理直接用，无需重导）。

