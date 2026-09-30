# ============================================================================
# PETR 检测 · mmdet3d 1.x Debug 变体（低分辨率 / batch 2 / 省内存）
#
# 基于 petr_det_mini_1xtrain.py 修改，仅用于调试/验证链路：
#   - 训练图像分辨率：ResizeMultiViewImage size (800, 320) -> (640, 384)
#     即 [H, W] = [384, 640]
#   - train batch_size: 1 -> 2
#   - dataloader 保持 num_workers=0 / persistent_workers=False（省内存）
#   - val/test batch 保持 1，避免 eval 时显存 OOM
# 其余结构/超参与原版一致（mini 数据、2 epoch + 2 次 eval）。
# ============================================================================
custom_imports = dict(imports=[
    'projects.PETR.petr',
    'mmdet3d.evaluation.metrics.nuscenes_metric',  # 注册 NuScenesMetric
])
default_scope = 'mmdet3d'
randomness = dict(seed=1, deterministic=False, diff_rank_seed=False)

point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
voxel_size = [0.2, 0.2, 8]
img_norm_cfg = dict(
    mean=[103.530, 116.280, 123.675], std=[57.375, 57.120, 58.395], to_rgb=False)
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
input_modality = dict(
    use_lidar=False, use_camera=True, use_radar=False, use_map=False,
    use_external=False)

model = dict(
    type='PETR',
    use_grid_mask=True,
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        mean=img_norm_cfg['mean'],
        std=img_norm_cfg['std'],
        bgr_to_rgb=False,
        pad_size_divisor=32),
    img_backbone=dict(
        type='VoVNetCP',
        spec_name='V-99-eSE',
        norm_eval=True,
        frozen_stages=-1,
        input_ch=3,
        out_features=('stage4', 'stage5')),
    img_neck=dict(
        type='CPFPN',
        in_channels=[768, 1024],
        out_channels=256,
        num_outs=2),
    pts_bbox_head=dict(
        type='PETRHead',
        num_classes=10,
        in_channels=256,
        num_query=100,
        LID=True,
        with_position=True,
        with_multiview=True,
        position_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
        code_weights=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        transformer=dict(
            type='PETRTransformer',
            decoder=dict(
                type='PETRTransformerDecoder',
                return_intermediate=True,
                num_layers=1,
                transformerlayers=dict(
                    type='PETRTransformerDecoderLayer',
                    attn_cfgs=[
                        dict(
                            type='MultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1),
                        dict(
                            type='PETRMultiheadAttention',
                            embed_dims=256,
                            num_heads=8,
                            dropout=0.1),
                    ],
                    feedforward_channels=512,
                    ffn_dropout=0.1,
                    operation_order=('self_attn', 'norm', 'cross_attn', 'norm',
                                     'ffn', 'norm')),
            )),
        bbox_coder=dict(
            type='NMSFreeCoder',
            post_center_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
            pc_range=point_cloud_range,
            max_num=300,
            voxel_size=voxel_size,
            num_classes=10),
        positional_encoding=dict(
            type='SinePositionalEncoding3D', num_feats=128, normalize=True),
        loss_cls=dict(
            type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25,
            loss_weight=2.0),
        loss_bbox=dict(type='L1Loss', loss_weight=0.25),
        loss_iou=dict(type='GIoULoss', loss_weight=0.0),
        train_cfg=dict(assigner=dict(
            type='HungarianAssigner3D',
            cls_cost=dict(type='FocalLossCost', weight=2.0),
            reg_cost=dict(type='BBox3DL1Cost', weight=0.25),
            iou_cost=dict(type='IoUCost', weight=0.0),
            pc_range=point_cloud_range))),
    train_cfg=dict(pts=dict(
        grid_size=[512, 512, 1],
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range,
        out_size_factor=4)),
    test_cfg=dict(pts=dict(
        max_per_img=100, post_center_range=[-61.2, -61.2, -10.0, 61.2, 61.2,
                                            10.0])))

train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    # [Debug] 分辨率 (800, 320) -> (640, 384)，即 [H, W] = [384, 640]，
    # 同步缩放相机内参（ResizeMultiViewImage）；keep_ratio=True 等比缩放
    dict(type='ResizeMultiViewImage', size=(640, 384), keep_ratio=True),
    dict(type='LoadAnnotations3D', with_bbox_3d=True, with_label_3d=True),
    dict(type='ObjectRangeFilter', point_cloud_range=point_cloud_range),
    dict(type='ObjectNameFilter', classes=class_names),
    dict(type='Pack3DDetInputs',
         keys=['img', 'gt_bboxes_3d', 'gt_labels_3d'],
         meta_keys=('img_path', 'ori_shape', 'img_shape', 'lidar2img', 'cam2img',
                    'lidar2cam', 'pad_shape', 'scale_factor', 'flip',
                    'img_norm_cfg', 'sample_idx', 'box_mode_3d', 'box_type_3d',
                    'lidar_path', 'num_pts_feats', 'timestamp')),
]
test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='ResizeMultiViewImage', size=(640, 384), keep_ratio=True),
    dict(type='Pack3DDetInputs', keys=['img'],
         meta_keys=('img_path', 'ori_shape', 'img_shape', 'lidar2img', 'cam2img',
                    'lidar2cam', 'pad_shape', 'scale_factor', 'flip',
                    'img_norm_cfg', 'sample_idx', 'box_mode_3d', 'box_type_3d',
                    'lidar_path', 'num_pts_feats', 'timestamp')),
]

data_root = 'data/nuscenes'

train_dataloader = dict(
    # [Debug] batch_size: 1 -> 2
    batch_size=2,
    num_workers=0,  # 7.4G 内存极限：去掉所有 worker 进程省内存
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='CustomNuScenesDataset',
        data_root=data_root,
        ann_file='petr0x_infos_train.pkl',
        data_prefix=dict(
            CAM_FRONT='samples/CAM_FRONT',
            CAM_FRONT_RIGHT='samples/CAM_FRONT_RIGHT',
            CAM_FRONT_LEFT='samples/CAM_FRONT_LEFT',
            CAM_BACK='samples/CAM_BACK',
            CAM_BACK_LEFT='samples/CAM_BACK_LEFT',
            CAM_BACK_RIGHT='samples/CAM_BACK_RIGHT',
            pts='samples/LIDAR_TOP'),
        pipeline=train_pipeline,
        classes=class_names,
        modality=input_modality,
        test_mode=False,
        use_valid_flag=True,
        box_type_3d='LiDAR'))

val_dataloader = dict(
    # [Debug] val batch 保持 1，避免 eval 时显存 OOM
    batch_size=1,
    num_workers=0,  # 7.4G 内存极限：去掉所有 worker 进程
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CustomNuScenesDataset',
        data_root=data_root,
        ann_file='petr0x_infos_val.pkl',
        data_prefix=dict(
            CAM_FRONT='samples/CAM_FRONT',
            CAM_FRONT_RIGHT='samples/CAM_FRONT_RIGHT',
            CAM_FRONT_LEFT='samples/CAM_FRONT_LEFT',
            CAM_BACK='samples/CAM_BACK',
            CAM_BACK_LEFT='samples/CAM_BACK_LEFT',
            CAM_BACK_RIGHT='samples/CAM_BACK_RIGHT',
            pts='samples/LIDAR_TOP'),
        pipeline=test_pipeline,
        classes=class_names,
        modality=input_modality,
        test_mode=True,
        box_type_3d='LiDAR'))

test_dataloader = val_dataloader

val_evaluator = dict(
    type='NuScenesMetric',
    data_root=data_root,
    ann_file=data_root + '/nuscenes_infos_val.pkl',
    metric='bbox')
test_evaluator = val_evaluator

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=2, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=2e-4, weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={'img_backbone': dict(lr_mult=0.1)}))

param_scheduler = [
    dict(type='CosineAnnealingLR', by_epoch=True, begin=0, end=2, T_max=2,
         eta_min=1e-5),
]

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=1),
    param_scheduler=dict(type='ParamSchedulerHook'),
    # 完全禁用 checkpoint（7.4G 内存机器，序列化是内存尖峰/被 OOM kill 主因）
    checkpoint=dict(type='CheckpointHook', interval=100, save_last=False,
                    max_keep_ckpts=0),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='Det3DVisualizationHook'))

# cudnn_benchmark=True：修复 RTX 40 系(Ada) 上反向卷积找不到 cuDNN engine 的
# "GET was unable to find an engine to execute this computation" 报错
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

log_level = 'INFO'
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
work_dir = './work_dirs/petr_det_mini_debug'
