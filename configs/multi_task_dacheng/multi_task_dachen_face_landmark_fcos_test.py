max_epochs=2
val_interval=1
lr=0.01
# runtime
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
    logger=dict(interval=12, type='LoggerHook'),
    param_scheduler=dict(type='ParamSchedulerHook'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    timer=dict(type='IterTimerHook'),
    visualization=dict(type='mmdet3d.DetVisualizationHookExt'))
env_cfg = dict(
    cudnn_benchmark=False,
    dist_cfg=dict(backend='nccl'),
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
log_level = 'INFO'
log_processor = dict(by_epoch=True, type='LogProcessor', window_size=50)
visualizer = dict(
    name='visualizer',
    type='mmdet3d.DetLocalVisualizerExt',
    vis_backends=[
        dict(type='LocalVisBackend'),
        dict(type='TensorboardVisBackend')
    ])
load_from = None
resume = False
find_unused_parameters = True
train_cfg = dict(max_epochs=max_epochs, type='EpochBasedTrainLoop', val_interval=val_interval)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# optimizer 
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=lr, momentum=0.9,weight_decay=0.0001),
    clip_grad=dict(max_norm=35, norm_type=2))

# learning rate
param_scheduler = [
    dict(
        type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(
        type='MultiStepLR',
        begin=0,
        end=max_epochs,
        by_epoch=True,
        milestones=[int(max_epochs*0.7), int(max_epochs*0.9)],
        gamma=0.1)
]

# model definition
obstacle_det_head = dict(
    type='FCOSHead',
    feat_channels=256,
    in_channels=256,
    loss_bbox=dict(loss_weight=1.0, type='IoULoss'),
    loss_centerness=dict(
        loss_weight=1.0, type='CrossEntropyLoss', use_sigmoid=True),
    loss_cls=dict(
        alpha=0.25,
        gamma=2.0,
        loss_weight=1.0,
        type='FocalLoss',
        use_sigmoid=True),
    num_classes=80,
    stacked_convs=4,
    strides=[
        8,
        16,
        32,
        64,
        128,
    ])

face_det_head = dict(
    type='mmdet3d.FCOSFaceLandmarkHead',
    feat_channels=256,
    in_channels=256,
    loss_bbox=dict(loss_weight=1.0, type='IoULoss'),
    loss_centerness=dict(
        loss_weight=1.0, type='CrossEntropyLoss', use_sigmoid=True),
    loss_cls=dict(
        alpha=0.25,
        gamma=2.0,
        loss_weight=1.0,
        type='FocalLoss',
        use_sigmoid=True),
    num_classes=1,
    stacked_convs=4,
    strides=[
        8,
        16,
        32,
        64,
        128,
    ])

head_test_cfg = dict(
        max_per_img=100,
        min_bbox_size=0,
        nms=dict(iou_threshold=0.5, type='nms'),
        nms_pre=1000,
        score_thr=0.05)

model = dict(
    type='MultiHeadDetector',
    data_preprocessor=dict(
        type='mmdet3d.Det3DDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_size_divisor=32),
    backbone=dict(
        type='ResNet',
        depth=50,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        frozen_stages=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=True,
        style='pytorch',
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet50')),
    neck=dict(
        type="FPN",
        in_channels=[256, 512, 1024, 2048],
        out_channels=256,
        start_level=1,
        add_extra_convs='on_input',
        num_outs=5),
    bbox_head=[face_det_head],
    test_cfg=[head_test_cfg],
    train_cfg = [None]
)


# Datasets
img_scale = (640, 640)
backend_args = None
train_batch_size = 2
keypoints_train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='mmcv.LoadAnnotations', with_bbox=True, with_label=True, with_keypoints=True),
    dict(type='mmcv.Resize', scale=img_scale, keep_ratio=True),
    dict(type='mmcv.RandomFlip', prob=0.5),
    dict(type='mmdet3d.Pack3DDetInputs', keys=['img', 
                                            'gt_bboxes',
                                            'gt_bboxes_labels',
                                            'gt_keypoints'])]
bbox_train_pipeline = [
        dict(type='LoadImageFromFile', backend_args=None),
        dict(type='mmcv.LoadAnnotations', with_bbox=True, with_label=True, with_keypoints=False),
        dict(type='mmcv.Resize', scale=img_scale, keep_ratio=True),
        dict(type='mmcv.RandomFlip', prob=0.5),
        dict(type='mmdet3d.Pack3DDetInputs', keys=['img', 
                                                'gt_bboxes',
                                                'gt_bboxes_labels'])]

train_dataloader = dict(
    batch_size=train_batch_size,
    dataset=dict(
        type = 'BalanceConcatDataset',
        repeat_factors = [1],
        datasets =[
            dict(
                type='WiderFaceLandmark',
                data_root='data/WIDERFace/',
                data_prefix=dict(img_path='WIDER_train/images'),
                ann_file='train/train.json',
                indices = 4,
                pipeline=keypoints_train_pipeline)
        ]),
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='DistributedMultiSourceSampler', shuffle=True, batch_size=train_batch_size))

val_dataloader = dict(
    batch_size=1,
    dataset=dict(
        type = 'BalanceConcatDataset',
        repeat_factors = [1],
        test_mode = True,
        datasets =[
        dict(
            type='WiderFaceLandmark',
            data_root='data/WIDERFace/',
            data_prefix=dict(img_path='WIDER_train/images'),
            ann_file='train/train.json',
            indices = 4,
            pipeline=keypoints_train_pipeline,
            test_mode=True)
    ]),
    drop_last=False,
    num_workers=1,
    persistent_workers=True,
    sampler=dict(type='DistributedMultiSourceSampler', shuffle=False, batch_size=1))

val_evaluator = dict(
    type='MultiDatasetsEvaluator',
    metrics=[
        dict(type='mmdet3d.CocoExtMetric',metric='bbox', process_dataset_flag=[0])],
    dataset_prefixes=['WiderFaceLandmark'])

test_dataloader = val_dataloader
test_evaluator = val_evaluator

inference_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='mmcv.Resize', scale=img_scale, keep_ratio=True),
    dict(type='mmcv.RandomFlip', prob=0.5),
    dict(type='mmdet3d.Pack3DDetInputs', keys=['img'])]