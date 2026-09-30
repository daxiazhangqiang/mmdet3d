# BEVOCC / Seg 多任务项目（AI 工作记忆 · AGENTS）

> 用途：给 AI/Copilot 快速理解本项目，避免重复踩坑。改动代码前先读相关小节。
> 所有结论均已在 mmdetection3d 仓库内验证。

## 任务与架构
- 一个模型、三个数据集、两个 head（`MultiHeadDetector` + `BalanceConcatDataset` + `DistributedMultiSourceSampler`）：
  - flag 0 = SUNRGBD 图像语义分割（14 类）→ `RGBSegHead`
  - flag 1 = COCO 动态 person/dog/cat（映射到 14 类的 11/12/13）→ `RGBSegHead`
  - flag 2 = OccScanNet BEV 2D OCC（64×64）→ `BEVOCCHead`（PETR 式 LID 位置编码 + cross-attn）
- 模型：MobileNetV2(out_indices=(1,2,3)) + FPN(24,32,64→128)；`dataset_head_map=[[0],[0],[1]]`。
- 代码在 `projects/BEVOCC/`：`seg/`（dataset/head/transforms/metrics）、`bevocc/`（同，另含 `bev_classes.py`、`ckpt_utils.py`）、`configs/`、`tools/`（test/inference/checkers）。
- 环境：conda `openmmlab`；torch2.1 / mmcv2.1 / mmdet3.3 / mmdet3d 1.4.0。
- 本机 RTX4060 8G + RAM 7.4G → dataloader 用 `num_workers=0, persistent_workers=False`。
- 踩坑：RTX40+torch2.1 反向报 "GET was unable to find an engine..." → 设 `env_cfg.cudnn_benchmark=True`；改 dataset meta 必须改 `self._metainfo`（`self.metainfo` 是 deepcopy）。

## 类别
- seg 14 类见 `seg/dataset.py::SUNRGBDSegDataset.METAINFO`（floor..cat）。
- BEVOCC 12→10 缩减（`bevocc/bev_classes.py`）：empty(0)+floor(2)→floor(0)；ceiling(1)+wall(3)→wall(1)；其余 4~11 平移到 2~9；255=unknown(ignore)。
- **unknown-as-class 模式**：`map_bev_labels(labels, unknown_to=10)` → 11 类；loss 用 `ignore_index=-100`（全部像素参与）。
- 所有 BEVOCC 类别/映射/配色集中在 `bev_classes.py`，各工具从 dataset METAINFO 取色，**不要到处硬编码**。

## BEV 投影（重要，易错）
- `cam2ego = T(-voxel_origin) @ cam_pose`；`lidar2cam = inv(cam2ego)`（ego 系 = 世界平移 -voxel_origin）。
- **ego 系格中心只用偏移 `g = ((ix+0.5)vs, (iy+0.5)vs, z)`，绝不能加 voxel_origin**（否则等价世界坐标重复平移，投影整体偏上、悬浮）。等价：`inv(cam2ego)@g ≡ inv(cam_pose)@(voxel_origin+g)`（数值验证 0 px）。
- 投影 Z 用**世界 Z**，转 ego：`z_ego = Z_world - voxel_origin[2]`；默认 Z=0 地面平面。
- 单目网格覆盖相机前 1~5.8m，约 75% 格是 unknown（视锥外）。

## RGB/BGR（已修，勿改回）
- palette 一律 **RGB**（METAINFO）；OpenCV 绘制/显示处必须 `[::-1]`。
- 已修文件：`mmdet3d/engine/hooks/check_ann_before_iter.py`（_draw_instances/_draw_seg_ann/_draw_bevocc_ann）、`check_bevocc_pipeline.py::project_bev_to_img`、`inference.py::colorize`（输出 BGR）/`make_legend`。
- 症状：unknown 变黑、window/table 颜色互换 = 又漏反转。

## BEVOCC unknown 处理
- ignore 版只监督可见区；unknown-as-class 实验（300e）结果：**mIoU 0.9836、IoU_unknown 0.9988、语义类 0.97~1.0，未塌缩**（学会"视锥外→unknown"空间先验，未知区不再预测 floor）。
- 用户决策：接受 unknown 作为类别训练（`bevocc_seg_unknown_cls_full_120e.py`）。
- 若需推理端过滤，用**列级视锥 mask**（`compute_frustum` 沿 Z 取 or），**不要用 Z=0 单平面判据**。

## 配置（projects/BEVOCC/configs/）
- `bevocc_seg.py`：全量模板（2e 快速验证，含正确 train/val split）。
- `bevocc_seg_overfit.py`：过拟合 mini（每数据集 20 样本，300e）。
- `bevocc_seg_overfit_unknown_cls.py`：unknown 进类别（11 类不忽略），300e；ckpt `work_dirs/bevocc_seg_overfit_unknown_cls/epoch_300.pth`。
- `bevocc_seg_unknown_cls_full_120e.py`：**全量训练版**——120e / val 10 / lr 5e-4 / 梯度累积 3 + clip_grad 35 / LinearLR warmup(2000 iter) + CosineAnnealing(60~120) / log_processor 记 grad_norm / unknown_to=10 / 全量 split（SUNRGBD train/val pkl、COCO split train/val、ScanNet split train/val）。
- 另：`configs/multi_task_dacheng/multi_task_dacheng_obstacle_pose_face_b16_120e_mobilenetv2_backbone_gradientsum.py`（obstacle/pose/face 三任务）。

## 命令
- 训练：`python tools/train.py projects/BEVOCC/configs/<cfg>.py`
- 评测+可视化：`python projects/BEVOCC/tools/test.py <cfg> <ckpt> --show-dir vis [--merge-bevocc-classes]`
  - 输出 `*_bevocc.png`（64×64）+ `*_bevocc_ovl.png`（原图叠加，Z=0 地面投影）。
- 管线检查：`python projects/BEVOCC/tools/check_bevocc_pipeline.py --config <cfg> [--checkpoint <pth>] [--merge-bevocc-classes]` → `*_proj.png` / `*_bevmap.png`。
- 旧 12 类 ckpt → 10 类：`bevocc/ckpt_utils.load_ckpt_merge_bevocc`。
- 图例：`projects/BEVOCC/docs/legend_bevocc.png`（10 类）、`legend_seg.png`（14 类）。

## 云端 / 数据（AutoDL）
- SSH：`ssh -p 40894 root@connect.nmb1.seetacloud.com`（密码见本机 `~/occsync.sh` 等，勿外传）。
- 数据：`/root/autodl-tmp/data/`（OccScanNet 102G、sunrgbd 88G、COCO2017 + seg_label_pcd + coco_dynamic_infos.json 已传）。
- 传输：`rsync -azP --partial` + **setsid** 后台 + 掉线重试（本环境 tmux 会被杀，勿用 tmux）。
- 人类可读完整记忆：`zhangqiang/BEVOCC_PROJECT_MEMORY.md`（云端 `/root/autodl-tmp/BEVOCC_PROJECT_MEMORY.md`）。
