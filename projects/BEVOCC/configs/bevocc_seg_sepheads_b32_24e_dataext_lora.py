# ============================================================================
# BEVOCC/seg · 多任务训练【静态/动态障碍物 head 拆分】(3 head) —— 数据扩充版
# （dataext：5 路数据源 = SUNRGBD / COCO / ScanNetBEV / ADE20K / scanframes_25k）
#
# 在 bevocc_seg_unknown_cls_full_24e_nomask.py (no-mask 方案 B) 基础上，把
# 原共享 RGBSegHead(14类) 拆成两个输出更小的独立分割头，结构性解耦 COCO
# person 对 SUNRGBD 静态障碍物的"劫持"，并避免 14 通道浪费：
#
#   head0 RGBSegHead —— 静态障碍物分割（10 类 0~9：floor..others）
#       数据源：SUNRGBD(flag0) / ADE20K(flag3) / scannet_frames_25k(flag4)，
#       三者各自映射并统一到静态 10 类；person/hanging 并入 others(9)
#       （SUNRGBDSegDataset(person_to_others=True)，静态源无 255 ignore 类）。
#       训练管线：ResizeSeg(keep_ratio) -> RandomFlipSeg -> ColorJitterSeg
#       -> RandomGaussianBlur(prob=0.2)。
#   head1 RGBSegHead —— 动态障碍物分割（只喂 COCO dynamic，flag1）
#       num_classes=4，独立编号：0=背景, 1=person, 2=cat, 3=dog。
#       背景由 ignore 改为**可学习类 0**（背景不再是零代价假阳性 → 解决
#       动态头在 person 上的过预测）。
#       COCODynamicDataset(dynamic4=True) 把原始 category_id 重映射为 0-3。
#   head2 BEVOCCHead —— 不变（ScanNet BEV 2D OCC，flag2）。
#
# dataset_head_map = [[0],[1],[2],[0],[0]]：静态源(SUNRGBD/ADE/scannet_frames)
# 批激活 head0、COCO 批激活 head1、ScanNet(BEV) 批激活 head2，backbone/FPN
# 三者共享；train/val 均为 5 路 BalanceConcatDataset，repeat_factors=[5,1,1,2,1]。
#
# 部署（RKNN）：
#   - ONNX 输出 3 路：static_seg_out(10ch) + dynamic_seg_out(4ch) +
#     bev_occ_out(11ch)。相比旧 14ch 单 seg head，新增动态 head 只多 4ch/层
#     （远小于 14ch），参数量/算力都比上一版(双14ch)更省。
#   - 若最终要合成一份统一语义图，动态 id(1/2/3=person/cat/dog)需在宿主机
#     再映射到你的全局标签表（0=背景区域通常落在静态的 floor/wall/unknown）。
# ============================================================================
# user settings
# ---- LoRA(stride8 主分类 + S32 BEV) 变体 (24e, base 全训) ----
# FPN 只保留 S8/S16/S32 三档（裁掉 S4）：backbone out_indices=(2,3,6) 通道
# 32/64/320。静态/动态分割都在 S8(out0) 主分类、无 S4 loss；只 S16(out1) 做
# aux loss；BEV OCC 在 S32(out2) 检测。head0 静态带 LoRA ctx_fuse(r=64)：
# S16->S8 低秩残差融合后喂主头/aux，验证对 floor→wall 泛化是否有效。其余
# 与 lora 基准一致：CE(加权)+Dice、aux 权重 0.5、lr=1e-3、24e、dataext 5 路。
max_epochs = 24
val_interval = 6
lr = 0.001
train_batch_size = 32
num_workers = 4
frozen_backbone_fpn=False  # True: 冻结 backbone+FPN，训练 seg/BEV head；False: 全部训练
load_from='/root/autodl-tmp/mmdetection3d/work_dirs/bevocc_seg_sepheads_b32_24e_dataext_lora/epoch_24.pth' if frozen_backbone_fpn else None
use_syncbn_backbone = True  # True: backbone+FPN 用 SyncBN；False: 用普通 BN
backbone_norm_cfg=dict(type='SyncBN', requires_grad=True) if use_syncbn_backbone else dict(type='BN', requires_grad=True)

# runtime
custom_imports = dict(
    imports=[
        'projects.BEVOCC.seg',
        'projects.BEVOCC.bevocc',
        'mmdet3d.datasets.balance_concat_dataset',
        'mmdet3d.datasets.samplers',
        'mmdet3d.models.detectors.multi_head_detector',
    ])
default_scope = 'mmdet3d'
randomness = dict(seed=1, deterministic=False, diff_rank_seed=False)
find_unused_parameters = True

# ---------------- 模型 ----------------
num_static_classes = 10   # 静态障碍物：floor..others (0~9，hanging 已并入 others)
num_dynamic_classes = 4   # 动态障碍物：0=背景, 1=person, 2=cat, 3=dog
num_bev_occ_classes = 11
point_cloud_range = [-2.5, -2.5, -0.5, 5.0, 5.0, 3.0]
position_range = point_cloud_range

model = dict(
    type='mmdet.MultiHeadDetector',
    data_preprocessor=dict(
        type='mmdet3d.Det3DDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32),
    backbone=dict(
        type='mmdet3d.MobileNetV2Ext',
        frozen=frozen_backbone_fpn,
        act_cfg=dict(type='LeakyReLU', negative_slope=0.1),
        out_indices=(2, 3, 6),  # stride 8/16/32, 通道 32/64/320（去 S4、加深到 S32）
        frozen_stages=-1,
        norm_cfg=backbone_norm_cfg,
        norm_eval=False,
        init_cfg=dict(
            type='Pretrained', checkpoint='open-mmlab://mmdet/mobilenet_v2')),
    neck=dict(
        type='mmdet3d.FPNExt',
        frozen=frozen_backbone_fpn,
        norm_cfg=backbone_norm_cfg,
        in_channels=[32, 64, 320],  # S8/S16/S32（对应 backbone out_indices 2/3/6）
        out_channels=128,   # 256->128：降计算量（FPN 是最大 MACs 来源），head in_channels 同步
        num_outs=3,
        start_level=0),
    bbox_head=[
        # ====== head0：静态障碍物分割（SUNRGBD/ADE/scannet_frames，10 类 0~9）======
        # [S8 主分类 / 仅 S16 aux] FPN 已裁掉 S4，只余 S8/S16/S32：
        #   主 head 用 FPN out0(stride8, 48x80)，无 S4 loss；aux 只挂 out1
        #   (stride16, 24x40) 一个轻量头，GT nearest 降采样对齐算 CE+Dice。
        # head0 静态头额外开 LoRA ctx_fuse(r=64)：S16(out1)->S8(out0) 低秩
        # 残差(shortcut)融合后喂主头/aux；head1(动态)不开启。
        # 注：主头 logits(/8) 在 loss/predict 会 bilinear 放大到 GT(/4) 比。
        dict(
            type='mmdet3d.RGBSegHead',
            in_channels=128,
            embed_dims=128,
            num_classes=num_static_classes,
            seg_level=0,               # 主分类 = FPN out0 = stride8（去 S4 后下标前移）
            aux_seg_levels=(1,),       # 仅 FPN out1 = stride16 做辅助 loss（S32 留给 BEV，不进 seg）
            aux_loss_weight=(0.5,),
            # [LoRA/idea#1] 静态头 coarse→fine 上下文融合：S16->S8
            # 低秩(r=64)+残差(shortcut) 融合后喂主头；head1(动态) 不开启。
            use_ctx_fuse=True,
            ctx_fuse_rank=64,
            # 静态分割：CE(加权) + Dice。class_weight 按三源有效混合像素占比
            # 设初版（floor~20%/wall~29% 为两大面类，door/window/sofa 2~5%，
            # cabinet/others~10%）。floor 是任务关键类（连续地面区）**不压低**
            # （权重 1.2 略高于 wall 1.0），避免大面积地面类被过度抑制碎片化；
            # 小占比类（door/window/sofa/bed/others）升权补学习。
            # Dice 为区域型损失，对"连片正确"打分高，天然抑制 floor 这类
            # 连续区域的碎片化输出。
            loss_seg=[
                dict(
                    type='mmdet.CrossEntropyLoss',
                    ignore_index=255,
                    loss_weight=1.0,
                    avg_non_ignore=True,
                    class_weight=[
                        # floor/wall/door/window/table/chair/sofa/bed/cabinet/others
                        1.2, 1.0, 2.2, 2.0, 1.2, 1.2, 1.8, 1.8, 1.5, 2.5,
                    ]),
                dict(
                    type='SegDiceLoss',
                    ignore_index=255,
                    smooth=1.0,
                    loss_weight=1.0),
            ]),
        # ============ head1：动态障碍物分割（COCO，4 类 0~3）============
        # 同样 S8 主分类 + 仅 S16 aux；不开 ctx_fuse（与静态对照）。
        # cat/dog 占比 ~1% 且多为小目标，/8 分类较难恢复——本实验取舍。
        dict(
            type='mmdet3d.RGBSegHead',
            in_channels=128,
            embed_dims=128,
            num_classes=num_dynamic_classes,
            seg_level=0,               # 主分类 = FPN out0 = stride8
            aux_seg_levels=(1,),       # 仅 FPN out1 = stride16 aux（S32 留给 BEV）
            aux_loss_weight=(0.5,),
            # 动态分割：CE(加权) + Dice。内容区 4 类像素占比：背景 81.9% /
            # person 16.1% / cat 1.2% / dog 0.9%。背景=0 是真类（需被损失
            # 约束，不能忽略）；但 ResizeSeg(keep_ratio) 会把 letterbox 填充区
            # 置 255，所以 ignore_index 必须是 255（只忽略 pad，背景仍参与）。
            # CE 权重：背景 0.5（占比最大，够学"不是 person"）、person 1.0、
            # cat/dog 仅 ~1% 监督像素 ×4 补偿。Dice 每类独立归一化帮 cat/dog。
            loss_seg=[
                dict(
                    type='mmdet.CrossEntropyLoss',
                    ignore_index=255,  # 忽略 letterbox pad(255)，背景=0 是内容区真类
                    loss_weight=1.0,
                    avg_non_ignore=True,
                    class_weight=[0.5, 1.0, 4.0, 4.0]),
                dict(
                    type='SegDiceLoss',
                    ignore_index=255,
                    smooth=1.0,
                    loss_weight=1.0),
            ]),
        # ============ head2：BEVOCC（ScanNet，不变）============
        # [query 16x16 -> 输出 64x64] S32 只有 12x20=240 条射线 key，query 用
        # 32x32(1024) 已远超 key 数、多数只是插值冗余。改为 query 16x16=256
        # （≈240 key，真实解码分辨率 ~0.3m），decoder 后 bilinear 4x 上采样
        # 回 64x64 以对齐 GT/评估（64x64 细格本质是插值，真实独立 token=256）。
        # 省下的算力投入 transformer：heads 2->8（并行子空间，总 MACs 不变）、
        # layers 1->4（多轮“读证据 + BEV 格间传播”的迭代精化）；总 MACs ≈
        # 0.69x 旧的 32x32 单层，仍低于当前实现（要精确等值可把 num_layers 提到 6）。
        dict(
            type='mmdet3d.BEVOCCHead',
            in_channels=128,
            embed_dims=128,
            num_bev_occ_classes=num_bev_occ_classes,
            bev_h=16,              # BEV query 16x16 = 256 token
            bev_w=16,
            bev_out_h=64,          # 输出仍 64x64：decoder 后 bilinear 4x 上采样
            bev_out_w=64,
            bev_level=2,               # FPN out2 = stride32（BEV 在 S32 检测）
            with_position=True,
            use_key_mask=False,   # 方案 B：不用 key_padding_mask
            LID=True,
            depth_num=64,
            depth_start=0.5,
            position_range=position_range,
            transformer=dict(
                type='BEVOCCTransformer',
                embed_dims=128,
                num_heads=8,
                num_layers=4,
                ffn_channels=512,
                dropout=0.1),
            loss_bev_occ=dict(
                type='mmdet.CrossEntropyLoss',
                ignore_index=-100,
                loss_weight=1.0,
                avg_non_ignore=True,
                # BEVOCC 82% unknown：0.08 仍主导，再压到 0.04 配合拆分
                class_weight=[
                    1.0, 2.0, 4.0, 2.0, 3.0, 2.5, 1.5, 5.0, 2.0, 3.0,
                    0.04,
                ])),
    ],
    # flag0 SUNRGBD -> head0 静态；flag1 COCO -> head1 动态；
    # flag2 ScanNet(BEV) -> head2 BEV；flag3 ADE20K -> head0 静态；
    # flag4 scannet_frames_25k -> head0 静态（扩充静态障碍物）
    dataset_head_map=[[0], [1], [2], [0], [0]],
    head_loss_weight=[1.0, 1.0, 1.0],
    train_cfg=[None, None, None],
    test_cfg=[None, None, None])

# ---------------- 数据管线（与 nomask 一致）----------------
_seg_meta_keys = ('img_path', 'ori_shape', 'img_shape', 'scale_factor', 'flip',
                  'sample_idx')
_seg_resize = dict(
    type='ResizeSeg', size=(640, 384), keep_ratio=True, seg_map_size=(160, 96))
seg_train_pipeline = [
    dict(type='LoadRGBImage'),
    dict(type='LoadSegAnnotations'),
    _seg_resize,
    dict(type='RandomGaussianBlur', prob=0.2, sigma=(0.5, 1.5)),
    dict(type='PackRGBSegInputs', keys=['img'], meta_keys=_seg_meta_keys),
]
# 静态障碍物训练管线（SUNRGBD/ADE20K/scannet_frames 共用）：ResizeSeg 后加
# 随机水平翻转(RandomFlipSeg 同步翻 img+seg_map，不垂直) + 颜色抖动
# (ColorJitterSeg 只作用于图) + 高斯模糊(RandomGaussianBlur, 只作用于图)。
# 等比例缩放+pad(img=0/GT=255)；COCO 动态头/ScanNet BEV 管线无翻转但带模糊。
# 高斯模糊 prob 如需调低（防小目标边界糊），改 0.3 -> 0.15~0.2 即可。
sunrgbd_train_pipeline = [
    dict(type='LoadRGBImage'),
    dict(type='LoadSegAnnotations'),
    _seg_resize,
    dict(type='RandomFlipSeg', prob=0.5),
    dict(type='ColorJitterSeg', brightness=0.3, contrast=0.3,
         saturation=0.3, hue=0.03),
    dict(type='RandomGaussianBlur', prob=0.2, sigma=(0.5, 1.5)),
    dict(type='PackRGBSegInputs', keys=['img'], meta_keys=_seg_meta_keys),
]
seg_test_pipeline = [
    dict(type='LoadRGBImage'),
    dict(type='LoadSegAnnotations'),
    _seg_resize,
    dict(type='PackRGBSegInputs', keys=['img'], meta_keys=_seg_meta_keys),
]

_bev_meta_keys = ('img_path', 'ori_shape', 'img_shape', 'cam2img', 'lidar2cam',
                  'pad_shape', 'scale_factor', 'flip', 'box_type_3d',
                  'sample_idx', 'voxel_origin', 'voxel_size')
bev_train_pipeline = [
    dict(type='LoadBEVOCCImage'),
    dict(type='ResizeBEVOCC', size=(640, 384), keep_ratio=True),
    dict(type='RandomGaussianBlur', prob=0.2, sigma=(0.5, 1.5)),
    dict(type='LoadBEVOCCAnnotations', bev_map_size=(64, 64), unknown_to=10),
    dict(type='PackBEVOCCInputs', keys=['img'], meta_keys=_bev_meta_keys),
]
bev_test_pipeline = [
    dict(type='LoadBEVOCCImage'),
    dict(type='ResizeBEVOCC', size=(640, 384), keep_ratio=True),
    dict(type='LoadBEVOCCAnnotations', bev_map_size=(64, 64), unknown_to=10),
    dict(type='PackBEVOCCInputs', keys=['img'], meta_keys=_bev_meta_keys),
]

# ---------------- 数据集 ----------------
# SUNRGBD：person -> others(9)。others=除大类外其他障碍物/小目标，语义不混淆；
# 给"人区"提供监督，避免无监督区导致推理不稳。静态头 10 类(0~9)。
_sunrgbd_train = dict(
    type='mmdet3d.SUNRGBDSegDataset',
    data_root='data/sunrgbd',
    ann_file='sunrgbd_infos_train.pkl',
    data_prefix=dict(img='sunrgbd_trainval/image'),
    filter_unk_ratio=0.5,
    person_to_others=True,
    pipeline=sunrgbd_train_pipeline,  # 训练带随机水平翻转（图+seg_map 同步）
    test_mode=False)
_sunrgbd_val = dict(
    type='mmdet3d.SUNRGBDSegDataset',
    data_root='data/sunrgbd',
    ann_file='sunrgbd_infos_val.pkl',
    data_prefix=dict(img='sunrgbd_trainval/image'),
    filter_unk_ratio=0.5,
    person_to_others=True,  # person -> others(9)（静态 10 类方案 others=9）
    pipeline=seg_test_pipeline,
    test_mode=True)

# ADE20K：150类 -> SUNRGBD 静态 10 类（0~9，同 head0）。数据来自
# /root/autodl-tmp/data/ADEChallengeData2016（软链 data/ade20k），ann 用
# ade20k_infos.json（由 projects/BEVOCC/tools/prepare_ade20k_seg.py 生成）。
# 与 SUNRGBD 同为 flag0（激活 head0 静态分割），但单独成数据集以便按比例
# 采样与独立评估（ade_seg）。
_ade20k_train = dict(
    type='mmdet3d.ADE20KSegDataset',
    data_root='data/ade20k',
    ann_file='ade20k_infos.json',
    split='train',
    min_mapped_ratio=0.1,
    pipeline=sunrgbd_train_pipeline,  # 与 SUNRGBD 静态头一致的带翻转管线
    test_mode=False)
_ade20k_val = dict(
    type='mmdet3d.ADE20KSegDataset',
    data_root='data/ade20k',
    ann_file='ade20k_infos.json',
    split='val',
    min_mapped_ratio=0.1,
    pipeline=seg_test_pipeline,
    test_mode=True)

# scannet_frames_25k：ScanNet combined 41 类(0~40)，其 1~37 与 SUNRGBD seg37
# 同源同号，直接复用 SUNRGBD 映射到静态 10 类(person/other*->others)。ann 用
# scannet_frames_infos.json（projects/BEVOCC/tools/prepare_scannet_frames.py
# 生成），数据软链 data/scannet_frames_25k。与 SUNRGBD/ADE 同为 head0 静态源，
# 单独成数据集以便按比例采样与独立评估（scannet_seg）。
_scannet_frames_train = dict(
    type='mmdet3d.ScanNetFramesSegDataset',
    data_root='data/scannet_frames_25k',
    ann_file='scannet_frames_infos.json',
    split='train',
    min_mapped_ratio=0.1,
    pipeline=sunrgbd_train_pipeline,
    test_mode=False)
_scannet_frames_val = dict(
    type='mmdet3d.ScanNetFramesSegDataset',
    data_root='data/scannet_frames_25k',
    ann_file='scannet_frames_infos.json',
    split='val',
    min_mapped_ratio=0.1,
    pipeline=seg_test_pipeline,
    test_mode=True)

# COCO：dynamic4=True → GT 重映射 0=背景/1=person/2=cat/3=dog（背景成真类）
_coco_train = dict(
    type='mmdet3d.COCODynamicDataset',
    data_root='data/coco',
    ann_file='coco_dynamic_infos.json',
    data_prefix=dict(img=''),
    split='train',
    max_samples=0,
    filter_empty=True,
    dynamic4=True,
    pipeline=seg_train_pipeline,
    test_mode=False)
_coco_val = dict(
    type='mmdet3d.COCODynamicDataset',
    data_root='data/coco',
    ann_file='coco_dynamic_infos.json',
    data_prefix=dict(img=''),
    split='val',
    max_samples=0,
    filter_empty=True,
    dynamic4=True,
    pipeline=seg_test_pipeline,
    test_mode=True)

_scannet_train = dict(
    type='mmdet3d.BEVOCCScanNetDataset',
    data_root='data/OccScanNet',
    ann_file='bevocc_v2_infos.json',
    data_prefix=dict(img=''),
    split='train',
    unknown_to=10,
    pipeline=bev_train_pipeline,
    test_mode=False)
_scannet_val = dict(
    type='mmdet3d.BEVOCCScanNetDataset',
    data_root='data/OccScanNet',
    ann_file='bevocc_v2_infos.json',
    data_prefix=dict(img=''),
    split='val',
    unknown_to=10,
    pipeline=bev_test_pipeline,
    test_mode=True)

# repeat_factors（SUNRGBD/COCO/ScanNetBEV/ADE20K/scannet_frames）：静态源共
# 3 路(SUNRGBD/ADE/scannet_frames)，[5,1,1,2,1] 下静态总量≈5x7401+2x~1.1万
# +~2.2万≈8万/epoch，与原来 SUNRGBD 10x(8.2万) 相当但真实多样性大幅增加；
# 可按需再调。
train_dataloader = dict(
    batch_size=train_batch_size,
    num_workers=num_workers,
    persistent_workers=True,
    sampler=dict(
        type='DistributedMultiSourceSampler', shuffle=True,
        batch_size=train_batch_size),
    dataset=dict(
        type='mmdet.BalanceConcatDataset',
        # SUNRGBD/COCO/ScanNetBEV/ADE/scannet_frames
        repeat_factors=[3, 1, 1, 2, 1],
        datasets=[
            _sunrgbd_train, _coco_train, _scannet_train, _ade20k_train,
            _scannet_frames_train
        ]))

val_dataloader = dict(
    batch_size=1,
    num_workers=num_workers,
    persistent_workers=False,
    sampler=dict(
        type='DistributedMultiSourceSampler', shuffle=False, batch_size=1),
    dataset=dict(
        type='mmdet.BalanceConcatDataset',
        test_mode=True,
        repeat_factors=[1, 1, 1, 1, 1],
        datasets=[
            _sunrgbd_val, _coco_val, _scannet_val, _ade20k_val,
            _scannet_frames_val
        ]))

test_dataloader = val_dataloader

# 类别名（各 head 独立编号）
_static_names = (
    'floor', 'wall', 'door', 'window', 'table', 'chair', 'sofa', 'bed',
    'cabinet', 'others')
_dynamic_names = ('background', 'person', 'cat', 'dog')
_bev_names = (
    'floor', 'wall', 'window', 'chair', 'bed', 'sofa', 'table', 'tvs',
    'furn', 'objs', 'unknown')

# ---------------- 评估 ----------------
val_evaluator = dict(
    type='MultiDatasetsEvaluatorExt',
    metrics=[
        dict(
            type='RGBSegMetric',
            num_classes=num_static_classes,
            ignore_index=255,
            class_names=_static_names,
            prefix='sunrgbd_seg',
            process_dataset_flag=[0],
            present_only=True),
        dict(
            type='RGBSegMetric',
            num_classes=num_dynamic_classes,
            ignore_index=255,   # 忽略 letterbox pad(255)，背景=0 是内容区真类
            class_names=_dynamic_names,
            prefix='coco_seg',
            process_dataset_flag=[1],
            present_only=True),
        dict(
            type='BEVOCCMetric',
            num_bev_occ_classes=num_bev_occ_classes,
            ignore_index=-100,
            class_names=_bev_names,
            prefix='scan_bevocc',
            process_dataset_flag=[2],
            present_only=True),
        dict(
            # ADE20K 静态障碍物（与 head0 同 10 类）独立评估
            type='RGBSegMetric',
            num_classes=num_static_classes,
            ignore_index=255,
            class_names=_static_names,
            prefix='ade_seg',
            process_dataset_flag=[3],
            present_only=True),
        dict(
            # scannet_frames_25k 静态障碍物（同 10 类）独立评估
            type='RGBSegMetric',
            num_classes=num_static_classes,
            ignore_index=255,
            class_names=_static_names,
            prefix='scannet_seg',
            process_dataset_flag=[4],
            present_only=True),
    ],
    dataset_prefixes=['SUNRGBD', 'COCO', 'BEVOCC', 'ADE', 'SCANFRAMES'])
test_evaluator = val_evaluator

# ---------------- 训练/优化（与 nomask 一致，可再调）----------------
train_cfg = dict(
    type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=val_interval)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=lr, weight_decay=0.01),
    accumulative_counts=3,
    clip_grad=dict(max_norm=35, norm_type=2),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1)}))

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1.0e-5,
        by_epoch=False,
        begin=0,
        end=2000),
    dict(
        type='CosineAnnealingLR',
        eta_min=lr * 0.05,
        begin=max_epochs // 2,
        end=max_epochs,
        T_max=max_epochs // 2,
        by_epoch=True,
        convert_to_iter_based=True),
]

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=1),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=val_interval,
        save_best='auto',
        save_last=True,
        # 与 aspp.py 一致：需保留"第一个 val(ep6) + 最后(ep24)"两个 checkpoint
        # 做推理对比（lora vs aspp 同 ep 对照），故保留全部 val ckpt(6/12/18/24)。
        max_keep_ckpts=8),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='Det3DVisualizationHook'))

env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

log_level = 'INFO'
log_processor = dict(
    type='LogProcessor', window_size=50, by_epoch=True,
    custom_cfg=[dict(data_src='grad_norm', method_name='current',
                     log_name='grad_norm_current')])

custom_hooks = [
    dict(
        type='mmdet3d.CheckAnnBeforeIterHook',
        out_dir='check_annotations',
        max_vis_samples=60,
        interval=1,
        enabled=False,
    )
]

visualizer = dict(
    name='visualizer',
    type='mmdet3d.DetLocalVisualizerExt',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend')
    ])

# for onnx export：3 路输出（static_seg_out=10ch 静态、dynamic_seg_out=4ch、bev_occ_out=11ch）
onnx_export_cfg = dict(
    input_shape=(384, 640),    # [H, W]
    input_name=['input'],
    output_names=['static_seg_out', 'dynamic_seg_out', 'bev_occ_out']
)
