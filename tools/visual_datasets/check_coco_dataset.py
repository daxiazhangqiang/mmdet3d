import argparse
import os
import random

import cv2
import numpy as np
import mmdet3d.registry
import mmdet3d.datasets
from mmdet.registry import DATASETS
from mmengine.registry import DefaultScope
default_scope = DefaultScope.get_instance(f"{__file__}", scope_name='mmdet')

def visual_batch_sample(dataset, 
                        sample_num=50, 
                        out_dir='./vis_coco_result', 
                        post_pipeline=True,
                        RGB_pipeline=False,
                        keypoints=False):
        """随机采样 sample_num 张图片，将 bbox 和 5 个关键点可视化并保存。

        Args:
            sample_num (int): 采样数量
            out_dir (str): 输出目录
            post_pipeline(bool): 是输出dataset.get_data_info的原始标注，还是输出pipeline之后的可视化数据，
                也就是dataset.prepare_data返回的缩放后的图像和标注，这个post_pipeline的可视化，可以用于检查缩放后
                标注是否正确跟图像对应， 提示下图像和标注在dataset.prepare_data返回的dict字段['inputs', 'data_samples']
                获取。
                提示：pipeline的输出为dict, packed_results['inputs']['img']为缩放后[3,h,w]的图像。
                packed_results['data_samples'].gt_instances包含缩放后的bbox, labels, keypoints, 可以分别用
                data_sample.gt_instances.bboxes，data_sample.gt_instances.labels，data_sample.gt_instances.keypoints进行访问
                packed_results中img,bbox,labels,keypoints的数据类型都是tensor.
        """
        import torch

        os.makedirs(out_dir, exist_ok=True)
        total = len(dataset)
        indices = random.sample(range(total), min(sample_num, total))

        # 5 个关键点颜色: 左眼, 右眼, 鼻子, 左嘴角, 右嘴角
        kp_colors = [
            (255, 0, 255),  # 左眼 - 粉
            (0, 255, 0),    # 右眼 - 绿
            (0, 0, 255),    # 鼻子 - 红
            (255, 255, 0),  # 左嘴角 - 黄
            (0, 255, 255),  # 右嘴角 - 青
        ]

        saved = 0
        for idx in indices:
            if not post_pipeline:
                # ====== 原始标注可视化：从 get_data_info 直接读取原图 ======
                data_info = dataset.get_data_info(idx)
                img_path = data_info['img_path']
                img = cv2.imread(img_path)
                if img is None:
                    print(f'[跳过] 无法读取: {img_path}')
                    continue

                vis = img.copy()
                for inst in data_info.get('instances', []):
                    # bbox
                    x1, y1, x2, y2 = map(int, inst['bbox'])
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # blur
                    if 'blur' in inst:
                        cv2.putText(vis, f"blur:{inst['blur']:.2f}",
                                    (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5, (0, 255, 255), 1)

                    # 关键点 (only if keypoints=True)
                    if keypoints:
                        for li, kp in enumerate(inst.get('keypoints', [])):
                            x, y, v = int(kp[0]), int(kp[1]), kp[2]
                            color = kp_colors[li]
                            if v > 0.5:
                                cv2.circle(vis, (x, y), 4, color, -1)   # 实心 = 可见
                            else:
                                cv2.circle(vis, (x, y), 4, color, 1)    # 空心 = 不可见

                out_path = os.path.join(out_dir, f'{saved:04d}_{os.path.basename(img_path)}')
                cv2.imwrite(out_path, vis)
                print(f'[{saved + 1}/{len(indices)}] 保存: {out_path}  ({len(data_info.get("instances", []))} 个实例)')
            else:
                # ====== pipeline 之后的可视化：使用 prepare_data 获取缩放/翻转后的图像和标注 ======
                packed_results = dataset.prepare_data(idx)
                if packed_results is None:
                    print(f'[跳过] prepare_data 返回 None: idx={idx}')
                    continue

                # 1. 获取图像: packed_results['inputs']['img'] 为 [3, H, W] tensor
                inputs_dict = packed_results['inputs']
                if 'img' not in inputs_dict:
                    print(f'[跳过] packed_results["inputs"] 中无 img 键')
                    continue
                img_tensor = inputs_dict['img']  # [3, H, W] tensor
                # 转为 numpy HWC 格式用于 cv2 可视化
                img_np = img_tensor.cpu().numpy().transpose(1, 2, 0)  # [H, W, 3]

                # 反归一化：根据常见 pipeline 的归一化范围 [0,1] 还原到 [0,255]
                if img_np.dtype in [np.float32, np.float64]:
                    if img_np.max() <= 1.0:
                        img_np = (img_np * 255).astype(np.uint8)
                    else:
                        img_np = np.clip(img_np, 0, 255).astype(np.uint8)
                else:
                    img_np = img_np.astype(np.uint8)

                # 确保是 3 通道 BGR 图像（cv2 使用 BGR 顺序）
                if RGB_pipeline:
                    if img_np.ndim == 2:
                        img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
                    elif img_np.shape[2] == 1:
                        img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
                    elif img_np.shape[2] == 4:
                        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2BGR)
                    # 注意：pipeline 中的 Normalize 通常会将 RGB 归一化并转为 RGB 顺序，
                    # 而 cv2 默认 BGR，因此可能需要转换
                    # 由于 mmdet 的 LoadImageToNDArray 默认读成 RGB，pipeline 输出是 RGB，
                    # 所以这里需要 RGB -> BGR 以便 cv2 正确显示颜色
                    if img_np.shape[2] == 3:
                        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

                vis = img_np.copy()

                # 2. 获取 pipeline 处理后的标注
                data_sample = packed_results['data_samples']
                gt_instances = data_sample.gt_instances

                bboxes = gt_instances.bboxes       # [N, 4] tensor
                labels = gt_instances.labels        # [N] tensor
                kps_data = gt_instances.keypoints if hasattr(gt_instances, 'keypoints') else None  # [N, 5, 3] tensor (only if keypoints=True)

                num_instances = len(bboxes)
                for i in range(num_instances):
                    # bbox: [x1, y1, x2, y2]
                    x1, y1, x2, y2 = map(int, bboxes[i].cpu().numpy())
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # label
                    label_id = int(labels[i].cpu().item())
                    if label_id < len(dataset.METAINFO['classes']):
                        class_name = dataset.METAINFO['classes'][label_id]
                    else:
                        class_name = str(label_id)
                    cv2.putText(vis, class_name,
                                (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (0, 255, 255), 1)

                    # 关键点: [5, 3] -> (x, y, visibility) (only if keypoints=True)
                    if keypoints and kps_data is not None and len(kps_data) > i:
                        kps = kps_data[i].cpu().numpy()  # [5, 3]
                        for li in range(5):
                            x, y, v = int(kps[li, 0]), int(kps[li, 1]), kps[li, 2]
                            color = kp_colors[li]
                            if v > 0.5:
                                cv2.circle(vis, (x, y), 4, color, -1)   # 实心 = 可见
                            else:
                                cv2.circle(vis, (x, y), 4, color, 1)    # 空心 = 不可见

                # 获取原始文件名用于保存
                orig_data_info = dataset.get_data_info(idx)
                orig_img_name = os.path.basename(orig_data_info['img_path'])
                out_path = os.path.join(out_dir, f'{saved:04d}_post_{orig_img_name}')
                cv2.imwrite(out_path, vis)
                print(f'[{saved + 1}/{len(indices)}] 保存: {out_path}  ({num_instances} 个实例)')

            saved += 1

        print(f'\n完成！共保存 {saved} 张图像到 {out_dir}/')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Visualize COCO dataset')
    parser.add_argument('out_dir', type=str, help='保存图片的文件夹路径')
    parser.add_argument('--post_pipeline', type=int, default=1, choices=[0, 1],
                        help='当为0时，post_pipeline=False，可视化原始标注')
    parser.add_argument('--img_scale', type=int, nargs=2, default=[640, 640],
                        help='pipeline后的图像大小，默认(640,640)')
    parser.add_argument('--keypoints', type=int, default=0, choices=[0, 1],
                        help='是否可视化关键点，COCO默认无关键点')
    args = parser.parse_args()
    print(f"args: {args}")
    print(f"  out_dir: {args.out_dir}")
    print(f"  post_pipeline: {args.post_pipeline}")
    print(f"  img_scale: {args.img_scale}")
    print(f"  keypoints: {args.keypoints}")


    out_dir = args.out_dir
    post_pipeline = bool(args.post_pipeline)
    show_keypoints = bool(args.keypoints)
    img_scale = tuple(args.img_scale)
    train_pipeline = [
        dict(type='LoadImageFromFile', backend_args=None),
        dict(type='mmcv.LoadAnnotations', with_bbox=True, with_label=True, with_keypoints=False),
        dict(type='mmcv.Resize', scale=img_scale, keep_ratio=True),
        dict(type='mmcv.RandomFlip', prob=0.5),
        dict(type='mmdet3d.Pack3DDetInputs', keys=['img', 
                                                'gt_bboxes',
                                                'gt_bboxes_labels'])]          
    # 数据集配置
    data_root = 'data/coco_mini_only_bbox/'
    dataset_cfg =dict(
                type='mmdet3d.CocoDatasetExt',
                ann_file='annotations/instances_train2017.json',
                backend_args=None,
                min_bbox=[16,16],
                data_prefix=dict(img='train2017/'),
                data_root=data_root,
                filter_cfg=dict(filter_empty_gt=True, min_size=32),
                pipeline=train_pipeline)
    
    # dataset metainfo
    dataset = DATASETS.build(dataset_cfg)
    print(f"数据集长度: {len(dataset)}, METAINFO={dataset.METAINFO}")

    # 可视化
    data = dataset[10]
    print(f"data keys: {list(data.keys())}")
    visual_batch_sample(dataset, sample_num=50, out_dir=out_dir, post_pipeline=post_pipeline, keypoints=show_keypoints)