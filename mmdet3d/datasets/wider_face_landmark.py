import json
import os
import random

import cv2
import numpy as np
from mmengine.dataset import BaseDataset
from mmdet.registry import DATASETS

@DATASETS.register_module()
class WiderFaceLandmark(BaseDataset):
    """WIDERFace 人脸检测 + 5关键点数据集（基于 OpenMMLab BaseDataset）。

    标注 JSON 格式（由 visual_dataset.py 的 convert_label_to_json 生成）:
    {
        "metainfo": { ... },
        "data_list": [
            {
                "img_path": "相对路径",
                "height": 604,
                "width": 640,
                "instances": [
                    {
                        "bbox": [x1, y1, x2, y2],
                        "bbox_label": 1,
                        "keypoints": [[x,y,v], ...],  // 5个关键点
                        "blur": 0.5
                    }
                ]
            }
        ]
    }

    通过 parse_data_info 将 JSON 原始数据解析为 pipeline 可消费的标准格式，
    并补上 ignore_flag 等必需字段。
    """

    METAINFO = {
        'dataset_name':'WiderFaceLandmark',
        'CLASSES': ('face',), 
        'num_keypoints': 5,
        'sigmas': np.array([0.025, 0.025, 0.026, 0.035, 0.035]),
        'palette':[(220, 20, 60)],
        'keypoint_info':{
        0: dict(
            name='left_eye',
            id=0,
            color=[255, 0, 255],  # 紫红
            type='upper',
            swap='right_eye'),
        1: dict(
            name='right_eye',
            id=1,
            color=[0, 255, 0],  # 绿色
            type='upper',
            swap='left_eye'),
        2: dict(
            name='nose',
            id=2,
            color=[0, 0, 255],  # 红色
            type='upper',
            swap=''),
        3: dict(
            name='left_mouth_corner',
            id=3,
            color=[255, 255, 255],  # 白色
            type='lower',
            swap='right_mouth_corner'),
        4: dict(
            name='right_mouth_corner',
            id=4,
            color=[0, 255, 255],  # 黄色
            type='lower',
            swap='left_mouth_corner')}}

    def __init__(self, **kwargs):
        # for eval
        self.ann_id = 0
        super().__init__(**kwargs)


    def parse_data_info(self, raw_data_info: dict) -> dict:
        """解析单条数据信息。

        1. 拼接 img_path（data_prefix['img_path'] + 相对路径）
        2. 对每个 instance 补上 ignore_flag=0
        3. 将 keypoints 列表转成 numpy array 存入 gt_keypoints（方便可视化直接用）

        Args:
            raw_data_info (dict): JSON data_list 中的一条

        Returns:
            dict: 标准化的数据信息，包含:
                - img_path (str): 图片绝对路径
                - height, width (int): 图片尺寸
                - instances (list[dict]): 每个实例含 bbox, bbox_label, keypoints, ignore_flag, blur
        """
        data_info = dict()

        # 1. 拼接图片路径
        img_path = raw_data_info['img_path']
        prefix = self.data_prefix.get('img_path', '')
        if prefix and not os.path.isabs(img_path):
            data_info['img_path'] = os.path.join(prefix, img_path)
        else:
            data_info['img_path'] = img_path

        data_info['height'] = raw_data_info.get('height', 0)
        data_info['width'] = raw_data_info.get('width', 0)
        data_info['img_id'] = self.ann_id  # int, COCOeval 要求整数 img_id

        # 2. 处理 instances
        instances = []
        for inst in raw_data_info.get('instances', []):
            parsed_inst = dict(
                bbox=inst['bbox'],                     # [x1, y1, x2, y2]
                bbox_label=1,                           # face=0
                keypoints=inst.get('keypoints', []),    # list of 5 [x,y,v]
                ignore_flag=0,                          # mmdet LoadAnnotations 需要
            )
            if 'blur' in inst:
                parsed_inst['blur'] = inst['blur']
            instances.append(parsed_inst)
        # ============================================================
        # 将 instances (list[dict]) 转换为 YOLOX-Pose pipeline 所需的
        # 扁平 numpy 数组格式 (每张图的所有实例沿第 0 维拼接)
        # ============================================================
        n_gt = len(instances)
        kpt_num = 5  # 左眼/右眼/鼻子/左嘴角/右嘴角

        # --- 关键点坐标 [N, 5, 2] 与可见性 [N, 5] ---
        kpt_coords = np.zeros((n_gt, kpt_num, 2), dtype=np.float32)
        kpt_visible = np.zeros((n_gt, kpt_num), dtype=np.float32)
        # --- bbox [N, 4] xyxy ---
        bboxes = np.zeros((n_gt, 4), dtype=np.float32)
        # --- area [N] ---
        areas = np.zeros((n_gt,), dtype=np.float32)
        # --- bbox_score (GT 恒为 1) [N] ---
        bbox_scores = np.ones((n_gt,), dtype=np.float32)
        # --- category_id (COCO 1-indexed, face=1) [N] ---
        category_ids = np.ones((n_gt,), dtype=np.int64)
        # --- num_keypoints: 每个实例的可见关键点数 (与 COCO 逻辑一致) [N] ---
        num_kpts = np.zeros((n_gt,), dtype=np.int64)

        for i, inst in enumerate(instances):
            bboxes[i] = inst['bbox']
            w = bboxes[i, 2] - bboxes[i, 0]
            h = bboxes[i, 3] - bboxes[i, 1]
            areas[i] = w * h
            for k in range(kpt_num):
                kp = inst['keypoints'][k]  # [x, y, v]
                # 不可见关键点 (v <= 0) 坐标统一置为 (0,0)，与 COCO 格式保持一致
                if kp[2] <= 0:
                    kpt_coords[i, k, 0] = 0.
                    kpt_coords[i, k, 1] = 0.
                    kpt_visible[i, k] = 0.
                else:
                    kpt_coords[i, k, 0] = kp[0]
                    kpt_coords[i, k, 1] = kp[1]
                    kpt_visible[i, k] = kp[2]
            # 可见关键点计数: 坐标非 (0,0) 且 visibility > 0
            num_kpts[i] = np.count_nonzero(kpt_coords[i].max(axis=1))

        # --- 过滤无效实例 (无可见关键点) ---
        valid_mask = num_kpts > 0
        bboxes = bboxes[valid_mask]
        bbox_scores = bbox_scores[valid_mask]
        kpt_coords = kpt_coords[valid_mask]
        kpt_visible = kpt_visible[valid_mask]
        areas = areas[valid_mask]
        category_ids = category_ids[valid_mask]
        num_kpts = num_kpts[valid_mask]

        data_info['bbox'] = bboxes
        data_info['bbox_score'] = bbox_scores
        data_info['keypoints'] = kpt_coords
        data_info['keypoints_visible'] = kpt_visible
        data_info['area'] = areas
        data_info['category_id'] = category_ids
        data_info['num_keypoints'] = num_kpts

        # --- RandomFlip 翻转时需要的关键点对称映射 ---
        # 左眼(0)↔右眼(1), 鼻子(2)不变, 左嘴角(3)↔右嘴角(4)
        data_info['flip_indices'] = [1, 0, 2, 4, 3]

        # --- img_shape 供 RandomFlip 等 transform 使用 ---
        data_info['img_shape'] = (data_info['height'], data_info['width'])

        # --- raw_ann_info: COCO 格式原始标注，供 CocoMetric 无 ann_file 时评估 ---
        # 每个 dict 是 COCO 格式的单条 annotation，坐标在原始图像空间
        if self.test_mode:
            raw_ann_info = []
            for i in range(len(bboxes)):
                x1, y1, x2, y2 = bboxes[i]
                kpt_flat = []
                for k in range(kpt_num):
                    kpt_flat.extend([
                        float(kpt_coords[i, k, 0]),
                        float(kpt_coords[i, k, 1]),
                        int(kpt_visible[i, k])
                    ])
                ann = dict(
                    id=self.ann_id * 1000 + i,
                    image_id=self.ann_id,
                    category_id=1,
                    bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    keypoints=kpt_flat,
                    iscrowd=0,
                    area=float(areas[i]),
                    num_keypoints=int(num_kpts[i]),
                )
                raw_ann_info.append(ann)
            data_info['raw_ann_info'] = raw_ann_info

        data_info['id'] = self.ann_id
        self.ann_id += 1
        return data_info

    def visual_batch_sample(self, 
                            sample_num=50, 
                            out_dir='./vis_result', 
                            post_pipeline=True,
                            RGB_pipeline=False):
        """随机采样 sample_num 张图片，将 bbox 和 5 个关键点可视化并保存。

        Args:
            sample_num (int): 采样数量
            out_dir (str): 输出目录
            post_pipeline(bool): 是输出self.get_data_info的原始标注，还是输出pipeline之后的可视化数据，
                也就是self.prepare_data返回的缩放后的图像和标注，这个post_pipeline的可视化，可以用于检查缩放后
                标注是否正确跟图像对应， 提示下图像和标注在self.prepare_data返回的dict字段['inputs', 'data_samples']
                获取。
                提示：pipeline的输出为dict, packed_results['inputs']['img']为缩放后[3,h,w]的图像。
                packed_results['data_samples'].gt_instances包含缩放后的bbox, labels, keypoints, 可以分别用
                data_sample.gt_instances.bboxes，data_sample.gt_instances.labels，data_sample.gt_instances.keypoints进行访问
                packed_results中img,bbox,labels,keypoints的数据类型都是tensor.
        """
        import torch

        os.makedirs(out_dir, exist_ok=True)
        total = len(self)
        indices = random.sample(range(total), min(sample_num, total))

        # 5 个关键点颜色: 左眼, 右眼, 鼻子, 左嘴角, 右嘴角
        kp_colors = [
            (255, 0, 255),  # 左眼 - 粉
            (0, 255, 0),    # 右眼 - 绿
            (0, 0, 255),    # 鼻子 - 红
            (255, 255, 255),  # 左嘴角 - 白
            (0, 255, 255),  # 右嘴角 - 青
        ]

        saved = 0
        for idx in indices:
            if not post_pipeline:
                # ====== 原始标注可视化：从 get_data_info 直接读取原图 ======
                data_info = self.get_data_info(idx)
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

                    # 关键点
                    for li, kp in enumerate(inst.get('keypoints', [])):
                        x, y, v = int(kp[0]), int(kp[1]), kp[2]
                        color = kp_colors[li]
                        if v > 0.5:
                            cv2.circle(vis, (x, y), 4, color, -1)   # 实心 = 可见
                        else:
                            cv2.circle(vis, (x, y), 4, color, 1)    # 空心 = 不可见

                out_path = os.path.join(out_dir, f'{saved:04d}_{os.path.basename(img_path)}')
                cv2.imwrite(out_path, vis)
                print(f'[{saved + 1}/{len(indices)}] 保存: {out_path}  ({len(data_info.get("instances", []))} 个人脸)')
            else:
                # ====== pipeline 之后的可视化：使用 prepare_data 获取缩放/翻转后的图像和标注 ======
                packed_results = self.prepare_data(idx)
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
                keypoints = gt_instances.keypoints  # [N, 5, 3] tensor

                num_instances = len(bboxes)
                for i in range(num_instances):
                    # bbox: [x1, y1, x2, y2]
                    x1, y1, x2, y2 = map(int, bboxes[i].cpu().numpy())
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # label
                    label_id = int(labels[i].cpu().item())
                    if label_id < len(self.METAINFO['CLASSES']):
                        class_name = self.METAINFO['CLASSES'][label_id]
                    else:
                        class_name = str(label_id)
                    cv2.putText(vis, class_name,
                                (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                                0.5, (0, 255, 255), 1)

                    # 关键点: [5, 3] -> (x, y, visibility)
                    if keypoints is not None and len(keypoints) > i:
                        kps = keypoints[i].cpu().numpy()  # [5, 3]
                        for li in range(5):
                            x, y, v = int(kps[li, 0]), int(kps[li, 1]), kps[li, 2]
                            color = kp_colors[li]
                            if v > 0.5:
                                cv2.circle(vis, (x, y), 4, color, -1)   # 实心 = 可见
                            else:
                                cv2.circle(vis, (x, y), 4, color, 1)    # 空心 = 不可见

                # 获取原始文件名用于保存
                orig_data_info = self.get_data_info(idx)
                orig_img_name = os.path.basename(orig_data_info['img_path'])
                out_path = os.path.join(out_dir, f'{saved:04d}_post_{orig_img_name}')
                cv2.imwrite(out_path, vis)
                print(f'[{saved + 1}/{len(indices)}] 保存: {out_path}  ({num_instances} 个人脸)')

            saved += 1

        print(f'\n完成！共保存 {saved} 张图像到 {out_dir}/')

