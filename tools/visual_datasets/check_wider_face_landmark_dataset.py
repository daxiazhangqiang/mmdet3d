import argparse
import mmdet3d.registry
import mmdet3d.datasets
from mmdet.registry import DATASETS
from mmengine.registry import DefaultScope
default_scope = DefaultScope.get_instance(f"{__file__}", scope_name='mmdet')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize WIDER Face Landmark dataset')
    parser.add_argument('out_dir', type=str, help='保存图片的文件夹路径')
    parser.add_argument('--post_pipeline', type=int, default=1, choices=[0, 1],
                        help='当为0时，post_pipeline=False，可视化原始标注')
    parser.add_argument('--img_scale', type=int, nargs=2, default=[640, 640],
                        help='pipeline后的图像大小，默认(640,640)')
    args = parser.parse_args()
    print(f"args: {args}")
    print(f"  out_dir: {args.out_dir}")
    print(f"  post_pipeline: {args.post_pipeline}")
    print(f"  img_scale: {args.img_scale}")

    out_dir = args.out_dir
    post_pipeline = bool(args.post_pipeline)
    img_scale = tuple(args.img_scale)
    train_pipeline = [
        dict(type='LoadImageFromFile', backend_args=None),
        dict(type='mmcv.LoadAnnotations', with_bbox=True, with_label=True, with_keypoints=True),
        dict(type='mmcv.Resize', scale=img_scale, keep_ratio=True),
        dict(type='mmcv.RandomFlip', prob=0.5),
        dict(type='mmdet3d.Pack3DDetInputs', keys=['img', 
                                                'gt_bboxes',
                                                'gt_bboxes_labels',
                                                'gt_keypoints'])
    ]            
    # 数据集配置
    dataset_cfg = dict(
        type='WiderFaceLandmark',
        data_root='data/WIDERFace/',
        data_prefix=dict(img_path='WIDER_train/images'),
        ann_file='train/train.json',           # data_root + ann_file -> data/WIDERFace/train/train.json
        pipeline=train_pipeline)
    # dataset metainfo
    dataset = DATASETS.build(dataset_cfg)
    print(f"数据集长度: {len(dataset)}, METAINFO={dataset.METAINFO}")

    # 可视化
    data = dataset[10]
    print(f"data keys: {list(data.keys())}")
    dataset.visual_batch_sample(sample_num=50, out_dir=out_dir, post_pipeline=post_pipeline)