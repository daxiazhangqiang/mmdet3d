# user settings
max_epochs=6
val_interval=1
lr=5e-4
indices = None
img_scale = (640, 640)
train_batch_size = 16
train_shuffle=True
num_workers=8
cudnn_benchmark=True
persistent_workers = True if num_workers > 0 else False
use_syncbn_head=True
use_syncbn_backbone=True
head_norm_cfg=dict(type='SyncBN', requires_grad=True) if use_syncbn_head else dict(type='BN', requires_grad=True)
backbone_norm_cfg=dict(type='SyncBN', requires_grad=True) if use_syncbn_backbone else dict(type='BN', requires_grad=True)
frozen_backbone_fpn=True
load_from_cfg = 'work_dirs/multi_task_dacheng_obstacle_pose_face_b16_24e_mobilenetv2_22fps_headsbn_gradientsum/epoch_48.pth' if frozen_backbone_fpn else None
# runtime  dont change here
backend_args = None
default_scope = 'mmdet'
custom_imports = dict(
    imports=['mmdet3d.datasets.samplers',
            'mmdet3d.models.detectors.multi_head_detector', 
            'mmdet3d.datasets.balance_concat_dataset',
            'mmdet3d.datasets.wider_face_landmark'],
    allow_failed_imports=False)
auto_scale_lr = dict(base_batch_size=16, enable=False)
default_hooks = dict(
    checkpoint=dict(
        interval=-1, max_keep_ckpts=1, save_best='auto', type='CheckpointHook'),
    logger=dict(interval=1, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='DetVisualizationHook'))
env_cfg = dict(
    cudnn_benchmark=cudnn_benchmark,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
log_level = 'INFO'
log_processor = dict(by_epoch=True, type='LogProcessor', window_size=50,
    custom_cfg=[dict(data_src='grad_norm', method_name='current',
    log_name='grad_norm_current')])
visualizer = dict(
    name='visualizer',
    type='mmdet3d.DetLocalVisualizerExt',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend')
    ])
load_from = load_from_cfg
resume = False
find_unused_parameters = True
train_cfg = dict(max_epochs=max_epochs, type='EpochBasedTrainLoop', val_interval=val_interval)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# optimizer 
# gradient accumulation steps
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=lr, weight_decay=0.01),
    accumulative_counts=3,
    clip_grad=dict(max_norm=35, norm_type=2),
)
# learning rate
param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1.0e-5,
        by_epoch=False,
        begin=0,
        end=1000),
    dict(
        type='CosineAnnealingLR',
        eta_min=lr * 0.05,
        begin=max_epochs // 2,
        end=max_epochs,
        T_max=max_epochs // 2,
        by_epoch=True,
        convert_to_iter_based=True),
]

# model definition
obstacle_det_head = dict(
        type='YOLOXHead',
        num_classes=80,
        in_channels=128,
        feat_channels=128,
        stacked_convs=4,
        strides=(8, 16, 32),
        use_depthwise=False,
        norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
        act_cfg=dict(type='ReLU'),
        loss_cls=dict(
            type='CrossEntropyLoss',
            use_sigmoid=True,
            reduction='sum',
            loss_weight=1.0),
        loss_bbox=dict(
            type='IoULoss',
            mode='square',
            eps=1e-16,
            reduction='sum',
            loss_weight=5.0),
        loss_obj=dict(
            type='CrossEntropyLoss',
            use_sigmoid=True,
            reduction='sum',
            loss_weight=1.0),
        loss_l1=dict(type='L1Loss', reduction='sum', loss_weight=1.0))

person_keypoints_head = dict(
        _scope_ = 'mmpose',
        type='mmdet3d.YOLOXPoseHeadExt',
        num_keypoints=17,
        featmap_strides=(8, 16, 32),
        head_module_cfg=dict(
            num_classes=1,
            in_channels=128,
            feat_channels=128,
            widen_factor=1,
            stacked_convs=2,
            norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
            act_cfg=dict(type='ReLU')),
        prior_generator=dict(
            type='MlvlPointGenerator', offset=0, strides=[8, 16, 32]),
        assigner=dict(type='SimOTAAssigner', dynamic_k_indicator='oks'),
        overlaps_power=0.5,
        loss_cls=dict(type='BCELoss', reduction='sum', loss_weight=1.0),
        loss_bbox=dict(
            type='IoULoss',
            mode='square',
            eps=1e-16,
            reduction='sum',
            loss_weight=5.0),
        loss_obj=dict(
            type='BCELoss',
            use_target_weight=True,
            reduction='sum',
            loss_weight=1.0),
        loss_oks=dict(
            type='OKSLoss',
            reduction='none',
            metainfo='configs/_base_/datasets/coco_person_keypoints.py',
            norm_target_weight=True,
            loss_weight=30.0),
        loss_vis=dict(
            type='BCELoss',
            use_target_weight=True,
            reduction='mean',
            loss_weight=1.0),
        loss_bbox_aux=dict(type='L1Loss', reduction='sum', loss_weight=1.0),
)

face_keypoints_head = dict(
        _scope_ = 'mmpose',
        type='mmdet3d.YOLOXPoseHeadExt',
        num_keypoints=5,
        featmap_strides=(8, 16, 32),
        head_module_cfg=dict(
            num_classes=1,
            in_channels=128,
            feat_channels=128,
            widen_factor=1,
            stacked_convs=2,
            norm_cfg=dict(type='BN', momentum=0.03, eps=0.001),
            act_cfg=dict(type='ReLU')),
        prior_generator=dict(
            type='MlvlPointGenerator', offset=0, strides=[8, 16, 32]),
        assigner=dict(type='SimOTAAssigner', 
                      dynamic_k_indicator='oks',
                      oks_calculator=dict(type='PoseOKS',
                                          metainfo='configs/_base_/datasets/widerface_5pt_keypoints.py')),
        overlaps_power=0.5,
        loss_cls=dict(type='BCELoss', reduction='sum', loss_weight=1.0),
        loss_bbox=dict(
            type='IoULoss',
            mode='square',
            eps=1e-16,
            reduction='sum',
            loss_weight=5.0),
        loss_obj=dict(
            type='BCELoss',
            use_target_weight=True,
            reduction='sum',
            loss_weight=1.0),
        loss_oks=dict(
            type='OKSLoss',
            reduction='none',
            metainfo='configs/_base_/datasets/widerface_5pt_keypoints.py',
            norm_target_weight=True,
            loss_weight=30.0),
        loss_vis=dict(
            type='BCELoss',
            use_target_weight=True,
            reduction='mean',
            loss_weight=1.0),
        loss_bbox_aux=dict(type='L1Loss', reduction='sum', loss_weight=1.0),
)

model = dict(
    type='MultiHeadDetectorBN',
    data_preprocessor=dict(
        type='mmdet3d.Det3DDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32),
    backbone=dict(
        type='mmdet3d.MobileNetV2Ext',
        frozen=frozen_backbone_fpn,
        out_indices=(2, 4, 7),
        act_cfg=dict(type='LeakyReLU', negative_slope=0.1),
        norm_cfg=backbone_norm_cfg,
        init_cfg=dict(
            type='Pretrained', checkpoint='open-mmlab://mmdet/mobilenet_v2')),
    neck=dict(
        # 需用 mmdet3d.FPNExt：mmdet 原生 FPN 无 frozen 形参，且裸写 'FPNExt'
        # 在 default_scope='mmdet' 下会 KeyError: FPNExt is not in the mmdet::model registry
        type='mmdet3d.FPNExt',
        frozen=frozen_backbone_fpn,
        in_channels=[32, 96, 1280],
        out_channels=128,
        start_level=0,
        add_extra_convs='on_input',
        num_outs=3),
    bbox_head=[obstacle_det_head, person_keypoints_head, face_keypoints_head],
    train_cfg = [dict(assigner=dict(type='SimOTAAssigner', center_radius=2.5)), None, None],
    test_cfg=[
        dict(score_thr=0.01, nms=dict(type='nms', iou_threshold=0.65)),
        dict(
            score_thr=0.3,
            nms_thr=0.65),
        dict(
            score_thr=0.3,
            nms_thr=0.65)],
    head_loss_weight = [2.5,0.4,0.2]
)

# Datasets
# keypoints_train_pipeline = [
#     dict(type='LoadImageFromFile', backend_args=None),
#     dict(type='mmcv.LoadAnnotations', with_bbox=True, with_label=True, with_keypoints=True),
#     dict(type='mmcv.Resize', scale=img_scale, keep_ratio=True),
#     dict(type='mmcv.RandomFlip', prob=0.5),
#     dict(type='mmdet3d.Pack3DDetInputs', keys=['img', 
#                                             'gt_bboxes',
#                                             'gt_bboxes_labels',
#                                             'gt_keypoints'])]
bbox_train_pipeline = [
        dict(type='LoadImageFromFile', backend_args=None),
        dict(type='mmcv.LoadAnnotations', with_bbox=True, with_label=True, with_keypoints=False),
        dict(type='mmcv.Resize', scale=img_scale, keep_ratio=True),
        dict(type='mmcv.RandomFlip', prob=0.5),
        dict(type='mmdet3d.Pack3DDetInputs', keys=['img', 
                                                'gt_bboxes',
                                                'gt_bboxes_labels'])]

bbox_val_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='mmcv.Resize', scale=img_scale, keep_ratio=True),
    # If you don't have a gt annotation, delete the pipeline
    dict(type='mmcv.LoadAnnotations', with_bbox=True),
    dict(type='mmdet3d.Pack3DDetInputs', 
            keys=['img'],
            meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                    'scale_factor', 'instances'))
]
# YoloX 
codec = dict(_scope_='mmpose', type='YOLOXPoseAnnotationProcessor', input_size=img_scale)
pose_train_pipeline = [
    dict(type='mmpose.LoadImage', backend_args=None),
    dict(type='mmdet3d.PoseResize', scale=img_scale, keep_ratio=True),
    # dict(type='mmpose.YOLOXHSVRandomAug'),
    dict(type='mmpose.RandomFlip'),
    dict(type='mmpose.FilterAnnotations', by_kpt=True, by_box=True, keep_empty=False),
    dict(type='mmpose.GenerateTarget', encoder=codec),
    dict(type='mmdet3d.PackPoseInputsExt'),
]
pose_val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='mmpose.BottomupResize', input_size=img_scale),
    dict(
        type='mmdet3d.PackPoseInputsExt',
        meta_keys=('id', 'img_id', 'img_path', 'ori_shape', 'img_shape',
                   'input_size', 'input_center', 'input_scale', 'raw_ann_info'))
]
train_dataloader = dict(
    batch_size=train_batch_size,
    dataset=dict(
        type = 'BalanceConcatDataset',
        repeat_factors = [1,2,15],
        datasets =[
            dict(
                type='mmdet3d.CocoDatasetExt',
                min_bbox=[16,16],
                indices = indices,
                ann_file='annotations/instances_train2017.json',
                backend_args=backend_args,
                data_prefix=dict(img='train2017/'),
                data_root='data/coco/',
                filter_cfg=dict(filter_empty_gt=True, min_size=32),
                pipeline=bbox_train_pipeline),
            dict(
                indices = indices,
                type='mmpose.CocoDataset',
                metainfo=dict(from_file='configs/_base_/datasets/coco_person_keypoints.py'),
                data_root='data/coco/',
                data_mode='bottomup',
                filter_cfg=dict(filter_empty_gt=False, min_size=32),
                ann_file='annotations/person_keypoints_train2017.json',
                data_prefix=dict(img='train2017/'),
                pipeline=pose_train_pipeline,
            ),
            dict(
                type='WiderFaceLandmark',
                indices = indices,
                data_root='data/WIDERFace/',
                data_prefix=dict(img_path='WIDER_train/images'),
                ann_file='train/train.json',
                pipeline=pose_train_pipeline)
        ]),
    num_workers=num_workers,
    persistent_workers=persistent_workers,
    sampler=dict(type='DistributedMultiSourceSampler', shuffle=train_shuffle, batch_size=train_batch_size))

val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        type = 'BalanceConcatDataset',
        repeat_factors = [1,1,1],
        test_mode = True,
        datasets =[
        dict(
            type='mmdet3d.CocoDatasetExt',
            min_bbox=[16,16],
            indices = indices,
            data_root='data/coco/',
            ann_file='annotations/instances_val2017.json',
            data_prefix=dict(img='val2017/'),
            pipeline=bbox_val_pipeline,
            filter_cfg=dict(filter_empty_gt=True, min_size=32),
            backend_args=backend_args,
            test_mode=True),
        dict(
            type='mmpose.CocoDataset',
            metainfo=dict(from_file='configs/_base_/datasets/coco_person_keypoints.py'),
            indices = indices,
            data_root='data/coco/',
            data_mode='bottomup',
            ann_file='annotations/person_keypoints_val2017.json',
            data_prefix=dict(img='val2017/'),
            filter_cfg=dict(filter_empty_gt=False, min_size=32),
            test_mode=True,
            pipeline=pose_val_pipeline),
        dict(
            type='WiderFaceLandmark',
            indices = indices,
            test_mode=True,
            data_root='data/WIDERFace/',
            data_prefix=dict(img_path='WIDER_train/images'),
            ann_file='train/train.json',
            pipeline=pose_val_pipeline)
    ]),
    drop_last=False,
    num_workers=num_workers,
    persistent_workers=False,
    sampler=dict(type='DistributedMultiSourceSampler', shuffle=False, batch_size=1))

val_evaluator = dict(
    type='mmdet3d.MultiDatasetsEvaluatorExt',
    metrics=[
        dict(type='mmdet3d.CocoExtMetric',metric='bbox', process_dataset_flag=[0]),
        dict(type='mmdet3d.CocoKeypointsMetric', ann_file='data/coco/annotations/person_keypoints_val2017.json',
            score_mode='bbox',
            nms_mode='none',
            process_dataset_flag=[1]),
        dict(type='mmdet3d.CocoKeypointsMetric', ann_file= None,
            score_mode='bbox',
            nms_mode='none',
            process_dataset_flag=[2])],
    dataset_prefixes=['BBOX', 'POSE', 'FACE'])

test_dataloader = val_dataloader
test_evaluator = val_evaluator

# for infer
infer_freetest= False
infer_bbox=False
if infer_freetest:
    inference_pipeline = [
        dict(type='LoadImageFromFile', backend_args=None),
        dict(type='mmcv.Resize', scale=img_scale, keep_ratio=True),
        dict(type='mmdet3d.Pack3DDetInputs', keys=['img'])] if infer_bbox else pose_val_pipeline

    visualizer['type']= 'mmdet3d.DetLocalVisualizerExt' if infer_bbox else 'mmdet3d.PoseLocalVisualizerExt'

# for check pipeline
# custom_hooks = [
#     dict(
#         type='mmdet3d.CheckAnnBeforeIterHook',
#         out_dir='check_annotations',     # 保存到 work_dir/check_annotations/
#         max_vis_samples=150,              # 最多可视化 50 张
#         interval=1,                     # 每 10 个 iter 可视化一次
#         enabled=False,
#     )
# ]

# for onnx export
onnx_export_cfg = dict(
    input_shape = img_scale,
    input_name=['input'],
    output_names=['obt_cls_score_p3','obt_cls_score_p4','obt_cls_score_p5',
                  'obt_bbox_pred_p3','obt_bbox_pred_p4','obt_bbox_pred_p5',
                  'obt_objectnesses_p3','obt_objectnesses_p4','obt_objectnesses_p5',
                  'pose_cls_score_p3','pose_cls_score_p4','pose_cls_score_p5',
                  'pose_objectnesses_p3','pose_objectnesses_p4','pose_objectnesses_p5',
                  'pose_bbox_preds_p3','pose_bbox_preds_p4','pose_bbox_preds_p5',
                  'pose_kpt_offsets_p3','pose_kpt_offsets_p4','pose_kpt_offsets_p5',
                  'pose_kpt_vis_p3','pose_kpt_vis_p4','pose_kpt_vis_p5',
                  'face_cls_score_p3','face_cls_score_p4','face_cls_score_p5',
                  'face_objectnesses_p3','face_objectnesses_p4','face_objectnesses_p5',
                  'face_bbox_preds_p3','face_bbox_preds_p4','face_bbox_preds_p5',
                  'face_kpt_offsets_p3','face_kpt_offsets_p4','face_kpt_offsets_p5',
                  'face_kpt_vis_p3','face_kpt_vis_p4','face_kpt_vis_p5',
                  ]
)