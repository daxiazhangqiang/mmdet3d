# ============================================================================
# PETR BEVSeg（车道线）· Lite d1q256 640x384 · mmdet3d 1.x 训练配置（验证用）
#
# 目的：验证「数据(build-dataset 生成的 HDmaps) + 数据管线 + 模型(loss) +
#       backward + optimizer + eval(LaneSegMetric)」整条链路在 mmdet3d 1.x 下正常。
# 说明：
#   - 模型结构与 petrv2_BEVseg_lite_d1q256.py 一致（MobileNetV2 + CPFPN +
#     PETRHead_seg(num_lane=256, lane_map_size=64, embed_dims=128)），
#     另补 loss_dri/loss_lan/loss_veh（FocalLoss）。
#   - 本地用 v1.0-mini：ann_file/lane_ann_file 均用 build-dataset 生成的
#     HDmaps-final_infos_{train,val}.pkl（含检测 info + maps.map_mask）。
#   - 云服务器全量数据：把 data_root 换成 /data/Dataset/nuScenes/，ann_file 用
#     30f pkl、lane_ann_file 用 HDmaps-final_infos_*.pkl，并可在 pipeline 中加回
#     LoadMultiViewImageFromMultiSweepsFiles 多扫帧（with_time=False 时非必需）。
#   - 输出 all_lane_preds (1,1,3,4096)，GT 由 LoadMapsFromFiles_flattenf200f3
#     lane_map_size=64 缩放到 64x64 对齐。
# ============================================================================
custom_imports = dict(imports=['projects.PETR.petr'])
default_scope = 'mmdet3d'
randomness = dict(seed=1, deterministic=False, diff_rank_seed=False)

point_cloud_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
img_norm_cfg = dict(
    mean=[103.530, 116.280, 123.675], std=[57.375, 57.120, 58.395], to_rgb=False)
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
input_modality = dict(
    use_lidar=False, use_camera=True, use_radar=False, use_map=False,
    use_external=False)

# ---------------- 模型：Lite d1q256（lane_map_size=64） ----------------
model = dict(
    type='Petr3D_seg',
    use_grid_mask=True,
    data_preprocessor=dict(
        type='Det3DDataPreprocessor',
        mean=img_norm_cfg['mean'],
        std=img_norm_cfg['std'],
        bgr_to_rgb=False,
        pad_size_divisor=32),
    img_backbone=dict(
        type='mmdet.MobileNetV2',
        out_indices=(3, 5),      # out3=64ch@1/16, out5=160ch@1/32
        frozen_stages=-1,
        norm_eval=True),
    img_neck=dict(
        type='CPFPN',
        in_channels=[64, 160],
        out_channels=128,
        num_outs=2),
    pts_bbox_head=dict(
        type='PETRHead_seg',
        num_classes=10,
        in_channels=128,
        embed_dims=128,
        num_query=900,
        num_lane=256,
        blocks=[128, 64],        # 16x16 -> 32 -> 64
        lane_map_size=64,
        LID=True,
        with_position=True,
        with_multiview=True,
        with_se=True,
        with_time=False,
        with_multi=False,
        position_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
        transformer_lane=dict(
            type='PETRTransformer',
            decoder=dict(
                type='PETRTransformerDecoder',
                return_intermediate=False,
                num_layers=2,
                transformerlayers=dict(
                    type='PETRTransformerDecoderLayer',
                    attn_cfgs=[
                        dict(
                            type='PETRMultiheadAttention',
                            embed_dims=128,
                            num_heads=4,
                            attn_drop=0.1,
                            dropout_layer=dict(
                                type='Dropout', drop_prob=0.1)),
                        dict(
                            type='PETRMultiheadAttention',
                            embed_dims=128,
                            num_heads=4,
                            attn_drop=0.1,
                            dropout_layer=dict(
                                type='Dropout', drop_prob=0.1)),
                    ],
                    feedforward_channels=512,
                    ffn_dropout=0.1,
                    ffn_cfgs=dict(
                        type='FFN',
                        embed_dims=128,
                        feedforward_channels=512,
                        num_fcs=2,
                        ffn_drop=0.1,
                        act_cfg=dict(type='ReLU', inplace=True)),
                    operation_order=('self_attn', 'norm', 'cross_attn', 'norm',
                                     'ffn', 'norm')),
            )),
        positional_encoding=dict(
            type='SinePositionalEncoding3D', num_feats=64, normalize=True),
        # 车道分割损失（与旧版一致）
        loss_dri=dict(
            type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.5,
            loss_weight=2.0),
        loss_lan=dict(
            type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.5,
            loss_weight=2.0),
        loss_veh=dict(
            type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.5,
            loss_weight=2.0),
    ))

# ---------------- 数据管线 ----------------
# 归一化由 Det3DDataPreprocessor 完成（不要在管线里再 Normalize，避免二次归一化）
_meta_keys = ('img_path', 'ori_shape', 'img_shape', 'lidar2img', 'cam2img',
              'lidar2cam', 'pad_shape', 'scale_factor', 'flip', 'img_norm_cfg',
              'sample_idx', 'box_mode_3d', 'box_type_3d', 'lidar_path',
              'num_pts_feats', 'timestamp')
train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadMapsFromFiles_flattenf200f3', lane_map_size=64),
    dict(type='ResizeMultiViewImage', size=(640, 384), keep_ratio=True),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(type='Pack3DDetInputs_lane', keys=['img'], meta_keys=_meta_keys),
]
test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadMapsFromFiles_flattenf200f3', lane_map_size=64),
    dict(type='ResizeMultiViewImage', size=(640, 384), keep_ratio=True),
    dict(type='PadMultiViewImage', size_divisor=32),
    dict(type='Pack3DDetInputs_lane', keys=['img'], meta_keys=_meta_keys),
]

data_root = 'data/nuscenes'
_cam_prefix = dict(
    CAM_FRONT='samples/CAM_FRONT',
    CAM_FRONT_RIGHT='samples/CAM_FRONT_RIGHT',
    CAM_FRONT_LEFT='samples/CAM_FRONT_LEFT',
    CAM_BACK='samples/CAM_BACK',
    CAM_BACK_LEFT='samples/CAM_BACK_LEFT',
    CAM_BACK_RIGHT='samples/CAM_BACK_RIGHT',
    pts='samples/LIDAR_TOP')

train_dataloader = dict(
    batch_size=1,
    num_workers=0,  # 7.4G 内存：去掉 worker 进程
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='MultiCustomNuScenesDataset',
        data_root=data_root,
        ann_file='HDmaps-final_infos_train.pkl',
        lane_ann_file='HDmaps-final_infos_train.pkl',
        data_prefix=_cam_prefix,
        pipeline=train_pipeline,
        classes=class_names,
        modality=input_modality,
        test_mode=False,
        use_valid_flag=True,
        box_type_3d='LiDAR'))

val_dataloader = dict(
    batch_size=1,
    num_workers=0,
    persistent_workers=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='MultiCustomNuScenesDataset',
        data_root=data_root,
        ann_file='HDmaps-final_infos_val.pkl',
        lane_ann_file='HDmaps-final_infos_val.pkl',
        data_prefix=_cam_prefix,
        pipeline=test_pipeline,
        classes=class_names,
        modality=input_modality,
        test_mode=True,
        box_type_3d='LiDAR'))

test_dataloader = val_dataloader

val_evaluator = dict(type='LaneSegMetric')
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
    checkpoint=dict(type='CheckpointHook', interval=100, save_last=False,
                    max_keep_ckpts=0),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='Det3DVisualizationHook'))

# cudnn_benchmark=True：修复 RTX 40 系(Ada) 反向卷积 "GET was unable to find an
# engine to execute this computation" 报错
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))

log_level = 'INFO'
log_processor = dict(type='LogProcessor', window_size=50, by_epoch=True)
work_dir = './work_dirs/petr_bevseg_lite_d1q256_640x384'
