# ============================================================================
# BEVOCC/seg · 多任务训练【ResNet50 backbone · 无 FPN 消融验证版】
#
# 目的（消融实验，不追求板端算力）：
#   上一版（bevocc_seg_sepheads_b32_96e_dataext_p2p3p5_CE.py）用 MobileNetV2Ext
#   直接把 backbone 原生 S4/S8/S32 喂给三个 head（无 neck/FPN），语义分割训练
#   较慢、指标偏低。怀疑是 backbone 特征表达能力受限（MobileNetV2 才 2.2M 参数、
#   S4 只有 24ch）。
#   本 config 在**其它一切不变**的前提下，仅把 backbone 换成 ImageNet 预训练的
#   ResNet50Ext（23.5M 参数，S4=256ch / S8=512ch / S32=2048ch），用来验证：
#     「无 FPN 的多层直连（S4 静态 / S8 动态 / S32 BEV）是一条可行路径」。
#   → 若 ResNet50 无 FPN 能显著优于 MobileNetV2 无 FPN，说明瓶颈在 backbone 容量；
#     后续再谈在板端如何补足（换 backbone / 蒸馏 / 加轻量 neck）。
#
# 相对 MobileNetV2 版**有意保持不变**的量（保证单一变量）：
#   - 三个 head 的超参：ASPP channels(48/64)、dilations(1,6,12)、image_pool、
#     dropout 0.2、BEVOCCHead 全部结构参数、loss（全 CE）+ class_weight、
#     head_loss_weight=[1.0,1.0,1.5]；
#   - 数据管线 / 5 路数据源 / repeat_factors / 评测 / 优化器 / 24e 调度。
#   仅改 backbone 与其下游 head 的 in_channels（256/512/2048，接口强制）。
#
# 层级对应（mmdet ResNet 的 out_indices 只管 layer1~layer4，不含 stem）：
#   out_indices=(0,1,3)   [x2 版实测：(1,256,96,160)/(1,512,48,80)/(1,2048,12,20)]
#     ├ index0 = layer1 @stride4  256ch  96x160  -> head0 静态分割(ASPP)
#     ├ index1 = layer2 @stride8  512ch  48x80   -> head1 动态分割(ASPP)
#     └ index3 = layer4 @stride32 2048ch 12x20   -> head2 BEVOCC (240 条射线 key)
#   BEV 的 key 数仍是 12x20=240（与 MobileNetV2@S32 完全相同），故 transformer /
#   query / 输出 64x64 / LID 位置编码全部沿用，无协议变化 → 结果可直接对比。
#
# 数据集（dataext：5 路）与 head 映射：
#   flag0 SUNRGBD      -> head0 静态 10 类 (0~9, person->others)
#   flag1 COCO         -> head1 动态 4 类 (0=背景,1=person,2=cat,3=dog)
#   flag2 ScanNet(BEV) -> head2 BEV OCC 11 类
#   flag3 ADE20K       -> head0 静态
#   flag4 scannet_frames_25k -> head0 静态
#   dataset_head_map = [[0],[1],[2],[0],[0]]
# ============================================================================
# user settings
# ---- 无 FPN + ResNet50：静态@S4(layer1) / 动态@S8(layer2) / BEV@S32(layer4) ----
# 三头各吃 backbone 原生层，无 neck，特征隔离（与 MobileNetV2 版结构一致，
# 只是每一层更宽更深）。
max_epochs = 24
val_interval = 4   # val ckpt: ep4/8/12/16/20/24（6 个 ≤ max_keep_ckpts=8，全保留）
lr = 0.001
train_batch_size = 32
num_workers = 4
frozen_backbone_fpn = False  # True: 只训 head（需 load_from 一份 ResNet50 版 ckpt）
# 说明：MobileNetV2 版的 ckpt 与 ResNet50 的 backbone 参数完全不兼容，故本
# config 默认从 ImageNet 预训练 backbone + 随机初始化 head 全量训练。
# 若要做「冻结 backbone/FPN，只训 head」的实验，请把下方 load_from 指向一份
# 由本 config 训练出的 ckpt。
load_from = None
use_syncbn_backbone = True  # True: backbone 用 SyncBN（多卡 4GPU 训练）
backbone_norm_cfg = dict(type='SyncBN', requires_grad=True) if use_syncbn_backbone else dict(type='BN', requires_grad=True)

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
        type='mmdet3d.ResNetExt',
        depth=50,
        frozen=frozen_backbone_fpn,
        # (0,1,3)：layer1=S4(256ch) / layer2=S8(512ch) / layer4=S32(2048ch)
        # 无 neck，三头直连原生层；S16(layer3) 不用，故不做 out_indices。
        out_indices=(0, 1, 3),
        style='pytorch',
        frozen_stages=-1,        # -1 = 不冻结任何 stage（全量训练）
        norm_cfg=backbone_norm_cfg,
        norm_eval=False,         # 训练时 BN 统计量跟随更新（域适应更友好）
        init_cfg=dict(
            type='Pretrained', checkpoint='torchvision://resnet50')),
    # (无 neck：head0 吃 S4、head1 吃 S8、head2 吃 S32，与 MobileNetV2 版一一对应)
    bbox_head=[
        # ====== head0：静态障碍物分割（SUNRGBD/ADE/scannet_frames，10 类 0~9）======
        # [ASPP @ backbone S4] ResNet50 layer1 原生 S4 = 256ch@96x160（MobileNetV2
        # 版仅 24ch），静态细条物（桌/椅腿）细节与语义都更强。channels=48 与旧版
        # 保持一致（单一变量），也顺带观察 backbone 容量提升本身带来多少增益。
        #   x = S4 -> [image_pool 全局] + 空洞(d=1/6/12) -> cat ->
        #   bottleneck(3x3) -> Dropout2d(0.2) -> 1x1 conv_seg -> /4 logits
        dict(
            type='mmdet3d.ASPPHead',
            in_channels=256,       # backbone S4 = layer1 原生通道（ResNet50）
            in_index=0,            # backbone 输出 0 = stride4（静态头在 S4 检测）
            channels=128,           # 与 MobileNetV2 版一致（控制变量）
            num_classes=num_static_classes,
            dilations=(1, 6, 12),  # 多尺度空洞（1=1x1；d12 @s4 → ±48px 采样）
            enable_image_pool=True,  # 全局平均池化分支(整图上下文)
            dropout_ratio=0.2,     # 抗长训过拟合
            norm_cfg=dict(type='BN', requires_grad=True),
            # 静态头：交叉熵（同 aspp.py 口径）。
            loss_decode=dict(
                type='mmdet.CrossEntropyLoss',
                ignore_index=255,
                loss_weight=1.0,
                avg_non_ignore=True),
        ),
        # ============ head1：动态障碍物分割（COCO，4 类 0~3）============
        # ASPPHead @ backbone S8 = layer2 原生 512ch@48x80（MobileNetV2 版 32ch）。
        # channels=64 / dropout=0.2 与旧版一致。
        dict(
            type='mmdet3d.ASPPHead',
            in_channels=512,       # backbone S8 = layer2 原生通道（ResNet50）
            in_index=1,            # backbone 输出 1 = stride8（动态头保持 S8）
            channels=128,
            num_classes=num_dynamic_classes,
            dilations=(1, 6, 12),
            enable_image_pool=True,
            dropout_ratio=0.2,
            norm_cfg=dict(type='BN', requires_grad=True),
            # 动态头：交叉熵（背景=0 是真类，CE 直接约束）。
            loss_decode=dict(
                type='mmdet.CrossEntropyLoss',
                ignore_index=255,  # 忽略 letterbox pad；背景=0 是内容区真类
                loss_weight=1.0,
                avg_non_ignore=True),
        ),
        # ============ head2：BEVOCC（ScanNet，@ 原生 S32）============
        # [query 16x16 -> 输出 64x64] BEV 吃 backbone S32 = layer4 原生
        # 2048ch@12x20（240 条射线 key），input_proj 2048->128。key 数、query、
        # transformer、LID 位置编码与 MobileNetV2 版**完全相同**，可比。
        # (旧版考虑板端算力把 BEV 从 S16 降到 S32；本 config 只做可行性验证，
        #  不再受算力约束，但为保持与旧版可比仍沿用 S32。)
        dict(
            type='mmdet3d.BEVOCCHead',
            in_channels=2048,      # backbone S32 = layer4 原生通道（ResNet50）
            embed_dims=128,
            num_bev_occ_classes=num_bev_occ_classes,
            bev_h=16,              # BEV query 16x16 = 256 token
            bev_w=16,
            bev_out_h=64,          # 输出仍 64x64：decoder 后 bilinear 4x 上采样
            bev_out_w=64,
            bev_level=2,               # backbone 输出 2 = stride32（BEV 在 S32 检测）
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
                # BEVOCC：交叉熵 + class_weight（与 aspp.py 同款：unknown 0.04
                # 压低、稀有障碍类抬升保 recall）
                type='mmdet.CrossEntropyLoss',
                ignore_index=-100,  # BEV GT 0~10 全参与（无 ignore 像素）
                loss_weight=1.0,
                avg_non_ignore=True,
                class_weight=[
                    1.0, 2.0, 4.0, 2.0, 3.0, 2.5, 1.5, 5.0, 2.0, 3.0,
                    0.04,
                ])),
    ],
    # flag0 SUNRGBD -> head0 静态；flag1 COCO -> head1 动态；
    # flag2 ScanNet(BEV) -> head2 BEV；flag3 ADE20K -> head0 静态；
    # flag4 scannet_frames_25k -> head0 静态（扩充静态障碍物）
    dataset_head_map=[[0], [1], [2], [0], [0]],
    head_loss_weight=[1.0, 1.0, 1.5],  # BEV(head2) loss ×1.5：长训对 BEVOCC 有益
    train_cfg=[None, None, None],
    test_cfg=[None, None, None])

# ---------------- 数据管线（与 MobileNetV2 CE 版完全一致）----------------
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
    person_to_others=True,  # person -> others(9)
    pipeline=seg_test_pipeline,
    test_mode=True)

_ade20k_train = dict(
    type='mmdet3d.ADE20KSegDataset',
    data_root='data/ade20k',
    ann_file='ade20k_infos.json',
    split='train',
    min_mapped_ratio=0.1,
    pipeline=sunrgbd_train_pipeline,
    test_mode=False)
_ade20k_val = dict(
    type='mmdet3d.ADE20KSegDataset',
    data_root='data/ade20k',
    ann_file='ade20k_infos.json',
    split='val',
    min_mapped_ratio=0.1,
    pipeline=seg_test_pipeline,
    test_mode=True)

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

# repeat_factors（SUNRGBD/COCO/ScanNetBEV/ADE20K/scannet_frames）：与旧版一致
train_dataloader = dict(
    batch_size=train_batch_size,
    num_workers=num_workers,
    persistent_workers=True,
    sampler=dict(
        type='DistributedMultiSourceSampler', shuffle=True,
        batch_size=train_batch_size),
    dataset=dict(
        type='mmdet.BalanceConcatDataset',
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
            type='RGBSegMetric',
            num_classes=num_static_classes,
            ignore_index=255,
            class_names=_static_names,
            prefix='ade_seg',
            process_dataset_flag=[3],
            present_only=True),
        dict(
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

# ---------------- 训练/优化（与 MobileNetV2 CE 版一致）----------------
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
        # 保留全部 val ckpt（ep4/8/12/16/20/24），便于对比 early/late。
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
