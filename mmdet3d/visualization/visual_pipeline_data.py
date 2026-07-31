import os
import cv2
import mmcv
import numpy as np
import torch
from mmengine.structures import InstanceData, PixelData
from .local_visualizer_ext import DetLocalVisualizerExt

def draw_keypoints(image:np.array, keypoints:np.array, keypoint_info:dict):
    # 如果image是字符串路径，则读取图片
    if isinstance(image, str):
        img = cv2.imread(image)
        if img is None:
            raise FileNotFoundError(f"无法读取图片: {image}")
    else:
        img = image.copy()

    # 遍历每个对象(如每个人脸)的关键点
    for obj_kps in keypoints:
        # obj_kps形状为[n_keypoints, 3]，每个关键点为[x, y, visibility]
        for i, kp in enumerate(obj_kps):
            x, y, visibility = int(kp[0]), int(kp[1]), kp[2]

            # 根据keypoint_info获取该关键点的颜色，如果没有则使用默认颜色
            if i in keypoint_info:
                color = keypoint_info[i].get('color', [0, 255, 0])
            else:
                color = [0, 255, 0]  # 默认绿色

            # visibility为1时画实心圆，为0或-1时画空心圆
            if visibility == 1:
                cv2.circle(img, (x, y), 2, color, -1)   # 实心圆
            else:
                cv2.circle(img, (x, y), 2, color, 2)    # 空心圆

    return img


# vis data from pipeline before preprocess
def vis_pipeline_data(data, out_dir:str, out_file='', rgb2bgr=False, dataset_flag=0, type='gt'):
    visualizer = DetLocalVisualizerExt.get_current_instance()
    visualizer:DetLocalVisualizerExt
    dataset_meta={}
    if 'dataset_flag' in visualizer.dataset_meta:
        if 'dataset_flag' in data['data_samples'][0]:
            _dataset_flag = data['data_samples'][0].dataset_flag
        else:
            _dataset_flag = dataset_flag
        dataset_meta = visualizer.dataset_meta['origin_metainfo'][_dataset_flag]
    else:
        dataset_meta = visualizer.dataset_meta
    img_num = len(data['inputs']['img'])
    print("found image:img_num=2")
    for idx in range(img_num): 
        print(f"vis img [{idx}]...")
        img = data['inputs']['img'][idx].permute(1,2,0).cpu().numpy()
        if rgb2bgr:
            img = img[..., ::-1]
        if type == 'gt':
            instance_data = data['data_samples'][idx].gt_instances
        elif type == 'pred':
            instance_data = data['data_samples'][idx].pred_instances
        drawn_img = visualizer._draw_instances(
            image=img,
            instances=instance_data,
            classes=dataset_meta['classes'],
            palette=dataset_meta['palette']
        )
        if 'keypoints' in instance_data:
            if isinstance(instance_data.keypoints, torch.Tensor):
                keypoints_data = instance_data.keypoints.cpu().numpy()
            else:
                keypoints_data = np.array(instance_data.keypoints)
            print(f"keypoint_info={dataset_meta['keypoint_info']}")
            drawn_img = draw_keypoints(image=drawn_img, 
                                       keypoints=keypoints_data,
                                       keypoint_info=dataset_meta['keypoint_info'])
        os.makedirs(out_dir, exist_ok=True)
        if out_file == '':
            out_file_path = os.path.join(out_dir, os.path.basename(data['data_samples'][idx].img_path))
        else:
            out_file_path = os.path.join(out_dir, out_file)
        mmcv.imwrite(drawn_img, out_file_path)
    
    print(f"vis img done! saved in {out_dir}")
    