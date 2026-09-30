# ------------------------------------------------------------------------
# SUN RGB-D 语义分割数据集（14 类，mmdet 风格）
#
# 类别方案（0-based，静态在前、动态在后）：
#   0 floor     1 wall     2 door     3 window   4 hanging  5 table
#   6 chair     7 sofa     8 bed      9 cabinet  10 others  11 person
#   12 dog      13 cat
#
# 说明：
#   - 原始标注为 SUNRGBD 37 类（seg37list，1-based，0=未标注），通过类变量
#     `_class_mapping`（原始 37 类 id -> 训练类别 id）在线映射。
#   - 未标注（原始 0）以及任何未在 _class_mapping 中的 id -> ignore_index(255)。
#   - cat(12)/dog(13) 在 SUNRGBD 37 类分割中不存在（原始分割 seglistall 里
#     有但极稀疏：dog 10 张、cat 1 张），这两类保留给后续从 COCO 提取的数据。
#   - ann_file 用我们生成的 sunrgbd_infos_{train,val}.pkl（data_list 已含
#     seg_path，指向 sunrgbd_trainval/seg_label/{idx:06d}.png）。
# ------------------------------------------------------------------------
import os.path as osp

from mmengine.dataset import BaseDataset
from mmdet3d.registry import DATASETS

# =====================================================================
# 静态障碍物 10 类方案（单一来源）：
#   0 floor 1 wall 2 door 3 window 4 table 5 chair 6 sofa 7 bed
#   8 cabinet 9 others（others=大类外小目标；原 hanging(贴墙画/镜/海报/白板/
#   浴帘等小目标) 已并入 others，颜色沿用 hanging 的粉色）
# 旧 11 类(含 hanging=4) 的数据集映射会在 LoadSegAnnotations 出口统一重映射。
# =====================================================================
STATIC_CLASSES_10 = ('floor', 'wall', 'door', 'window', 'table', 'chair',
                     'sofa', 'bed', 'cabinet', 'others')
STATIC_PALETTE_10 = [
    (0, 160, 0), (180, 255, 0), (139, 90, 43), (0, 170, 220), (255, 128, 0),
    (220, 60, 60), (200, 0, 160), (120, 60, 200), (30, 70, 200),
    (255, 105, 180),  # others = 粉（hanging 并入后沿用其粉色）
]

# 旧 11 类目标值 -> 新 10 类目标值：
#   4 hanging -> 9 others；5 table..10 others 整体左移(5->4 ... 10->9)；
#   11(旧 SUNRGBD person 槽位) -> 9（person 也并入 others）
_OLD11_TO_10 = {4: 9, 5: 4, 6: 5, 7: 6, 8: 7, 9: 8, 10: 9, 11: 9}


def _map_static11_to_10(mapping):
    """把数据集映射表（旧 11 类目标值 0~10/11）重映射为 10 类目标值(0~9)。"""
    return {raw: _OLD11_TO_10.get(t, t) for raw, t in mapping.items()}


@DATASETS.register_module()
class SUNRGBDSegDataset(BaseDataset):
    """SUN RGB-D 语义分割数据集。

    Args:
        ann_file (str): sunrgbd_infos_{train,val}.pkl 路径。
        pipeline (list[dict]): 数据管线。
        data_root (str): 数据根目录（data/sunrgbd）。
        data_prefix (dict): 例如 dict(img='sunrgbd_trainval/image')。
        default_cam_key (str): pkl images 里使用的相机键，默认 'CAM0'。
        test_mode (bool): 是否为测试模式。
    """

    METAINFO = dict(
        classes=STATIC_CLASSES_10,
        palette=list(STATIC_PALETTE_10),
        seg_scheme=('SUNRGBD 37-class -> static 10-class (0~9); '
                    'hanging/person -> others(9)'),
        ignore_index=255,
        num_classes=10)

    # 原始 37 类 (1-based, seg37list) -> 旧 11 类目标值(0~10/11)。
    # 未列出的 id（含 0）-> ignore_index(255)。
    # 注意：下表数值为旧 11 类(含 hanging=4)编号，LoadSegAnnotations 出口会用
    # _map_static11_to_10 统一重映射为 10 类(hanging/person -> others=9)。
    _class_mapping = {
        1: 1,    # wall        -> wall
        2: 0,    # floor       -> floor
        3: 9,    # cabinet     -> cabinet
        4: 8,    # bed         -> bed
        5: 6,    # chair       -> chair
        6: 7,    # sofa        -> sofa
        7: 5,    # table       -> table
        8: 2,    # door        -> door
        9: 3,    # window      -> window
        10: 9,   # bookshelf   -> cabinet
        11: 4,   # picture     -> hanging
        12: 9,   # counter     -> cabinet
        13: 3,   # blinds      -> window
        14: 5,   # desk        -> table
        15: 9,   # shelves     -> cabinet
        16: 3,   # curtain     -> window
        17: 9,   # dresser     -> cabinet
        18: 10,  # pillow      -> others(小物件)
        19: 4,   # mirror      -> hanging
        20: 0,   # floor_mat   -> floor
        21: 10,  # clothes     -> others
        22: 1,   # ceiling     -> wall
        23: 10,  # books       -> others
        24: 9,   # fridge      -> cabinet
        25: 9,   # tv          -> cabinet
        26: 10,  # paper       -> others
        27: 10,  # towel       -> others
        28: 4,   # shower_curtain -> hanging
        29: 10,  # box         -> others
        30: 4,   # whiteboard  -> hanging
        31: 11,  # person      -> person
        32: 9,   # night_stand -> cabinet
        33: 9,   # toilet      -> cabinet
        34: 9,   # sink        -> cabinet
        35: 10,  # lamp        -> others(台灯小物件)
        36: 9,   # bathtub     -> cabinet
        37: 10,  # bag         -> others
    }

    def __init__(self,
                 ann_file,
                 pipeline=[],
                 data_root=None,
                 data_prefix=dict(img='sunrgbd_trainval/image'),
                 default_cam_key='CAM0',
                 filter_unk_ratio=0.5,
                 person_to_ignore=False,
                 person_to_others=False,
                 test_mode=False,
                 **kwargs):
        self.default_cam_key = default_cam_key
        self.filter_unk_ratio = filter_unk_ratio
        self.person_to_ignore = person_to_ignore
        self.person_to_others = person_to_others
        super().__init__(
            ann_file=ann_file,
            pipeline=pipeline,
            data_root=data_root,
            data_prefix=data_prefix,
            test_mode=test_mode,
            # 关闭序列化（serialize 会清空 self.data_list，覆盖的
            # get_data_info 需要直接访问），数据量小内存开销可忽略
            serialize_data=False,
            **kwargs)

    def load_data_list(self):
        """从 pkl 加载 data_list（data_list 条目含 images/seg_path 等）。"""
        from mmengine.fileio import load
        data = load(self.ann_file)
        if isinstance(data, dict):
            data_list = data['data_list']
        else:
            data_list = list(data)
        return data_list

    def filter_data(self):
        """过滤规则：未标注像素占比过高的样本丢弃。

        未标注 = 原始类别 0（映射到 14 类后即 ignore_index=255）。
        若某张图未标注像素占比 > filter_unk_ratio（默认 0.5），
        说明该图标注噪声过大，直接过滤，避免影响训练。
        """
        if not self.filter_unk_ratio:
            return self.data_list
        import cv2
        keep = []
        for info in self.data_list:
            seg_path = info['seg_path']
            if not osp.isabs(seg_path):
                seg_path = osp.join(self.data_root, seg_path)
            seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
            if seg is None:
                continue
            if (seg == 0).mean() <= self.filter_unk_ratio:
                keep.append(info)
        print(f'[SUNRGBDSegDataset] 过滤未标注占比 >{self.filter_unk_ratio} '
              f'样本: {len(self.data_list)} -> {len(keep)}')
        return keep

    def get_data_info(self, index):
        """把原始 info 解析为管线输入 dict（含 img_path / seg_path / 映射）。

        注意：mmengine 的 _join_prefix() 已把 data_prefix 与 data_root 拼接，
        因此 data_prefix['img'] 已是形如 'data/sunrgbd/sunrgbd_trainval/image'
        的完整相对路径，img 直接 join data_prefix 即可；seg_path 单独再拼
        data_root。
        """
        info = self.data_list[index]
        cam_info = info['images'][self.default_cam_key]
        img_prefix = self.data_prefix.get('img', '')
        if img_prefix:
            img_path = osp.join(img_prefix, cam_info['img_path'])
        else:
            img_path = osp.join(self.data_root, cam_info['img_path'])

        seg_path = info['seg_path']
        if not osp.isabs(seg_path):
            seg_path = osp.join(self.data_root, seg_path)

        # 用 pkl 里的原始图像编号作为 sample_idx，便于与原始数据集对照
        if 'lidar_points' in info and 'lidar_path' in info['lidar_points']:
            sample_idx = int(
                info['lidar_points']['lidar_path'].split('.')[0])
        else:
            sample_idx = index

        # 静态 11 类拆分时 person(原始 31) 的处理方式（二选一）：
        #   - person_to_ignore=True : 从映射排除 -> 31 置 ignore(255)（旧行为）
        #   - person_to_others=True : 31 -> others(10)。others 定义为"除大类外
        #     的其他障碍物"，语义不混淆；给人出现的区域提供监督，避免"人区无
        #     监督 -> 推理不稳"。
        mapping = dict(self._class_mapping)
        if self.person_to_ignore:
            mapping.pop(31, None)
        elif self.person_to_others:
            mapping[31] = 10  # person -> others(旧编号；LoadSeg 出口重映射为 9)

        return dict(
            img_path=img_path,
            seg_path=seg_path,
            img_shape=tuple(cam_info['img_shape'][:2])
            if 'img_shape' in cam_info else (int(cam_info['height']),
                                             int(cam_info['width'])),
            sample_idx=sample_idx,
            seg_class_mapping=mapping,
            ignore_index=self.METAINFO['ignore_index'])


@DATASETS.register_module()
class COCODynamicDataset(BaseDataset):
    """COCO person/dog/cat 动态障碍物语义分割数据集。

    数据由 projects/BEVOCC/tools/prepare_coco_dynamic.py 生成：
      - seg_label_pcd/{id:012d}.png：8-bit PNG，像素值 = COCO 官方 category_id
        （person=1 / dog=18 / cat=17，0 = 未标注背景）。
      - coco_dynamic_infos.json：RGB 图像路径 <-> seg 路径 + 实例明细。

    本类把 COCO 原始 category_id 在线映射到 SUNRGBDSegDataset 的 14 类 id：
      person(1) -> 11, dog(18) -> 12, cat(17) -> 13；
      0 / 其余 id -> ignore_index(255)（背景不参与训练，静态类由 SUNRGBD 提供）。

    Args:
        ann_file (str): coco_dynamic_infos.json 路径。
        pipeline (list[dict]): 数据管线（同 SUNRGBD 的 Load/Resize/Pack）。
        data_root (str): 数据根目录（data/coco）。
        data_prefix (dict): 默认 dict(img='')，img_path 直接相对 data_root。
        split (str): 只取 json 中该 split 的样本（'train'/'val'）。
        max_samples (int): 每个 split 最多取多少样本（0=不限制；用于快速
            验证管线/训练流程时设小值，正式训练去掉）。
        filter_empty (bool): 初始化时过滤掉分割图全为背景(0) 的样本。
        test_mode (bool): 是否测试模式。
    """

    # 与 SUNRGBD 完全一致的 14 类方案 + palette，保证可与 SUNRGBD 联合训练
    METAINFO = dict(
        classes=SUNRGBDSegDataset.METAINFO['classes'],
        palette=SUNRGBDSegDataset.METAINFO['palette'],
        seg_scheme='COCO official category_id -> SUNRGBD 14-class (0-based)',
        ignore_index=255,
        num_classes=14)

    # COCO 官方 category_id（instances json 原始 id）-> SUNRGBD 14 类 (0-based)
    #   person=1 -> 11, dog=18 -> 12, cat=17 -> 13
    # 未列出的 id（含 0=背景）-> ignore_index(255)。
    _class_mapping = {1: 11, 18: 12, 17: 13}

    def __init__(self,
                 ann_file,
                 pipeline=[],
                 data_root=None,
                 data_prefix=dict(img=''),
                 split='train',
                 max_samples=0,
                 filter_empty=True,
                 dynamic4=False,
                 test_mode=False,
                 **kwargs):
        self.split = split
        self.max_samples = max_samples
        self.filter_empty = filter_empty
        # dynamic4：动态头独立 4 类方案（0=背景, 1=person, 2=cat, 3=dog），
        # 背景由 ignore 改为可学习类 0，让动态头学会"不是 person"，解决其在
        # person 上的过预测（背景不再是零代价假阳性）。
        # 原始 PNG 值: person=1, dog=18, cat=17, 背景=0。
        if dynamic4:
            self._class_mapping = {0: 0, 1: 1, 17: 2, 18: 3}
        super().__init__(
            ann_file=ann_file,
            pipeline=pipeline,
            data_root=data_root,
            data_prefix=data_prefix,
            test_mode=test_mode,
            serialize_data=False,
            **kwargs)

    def load_data_list(self):
        """从 coco_dynamic_infos.json 加载 data_list，并按 split 过滤。"""
        import random
        from mmengine.fileio import load
        data = load(self.ann_file)
        if isinstance(data, dict) and 'data_list' in data:
            data_list = data['data_list']
        else:
            data_list = list(data)
        if self.split:
            data_list = [
                info for info in data_list
                if info.get('split', '') == self.split
            ]
        if self.max_samples and self.max_samples > 0 \
                and len(data_list) > self.max_samples:
            # 固定种子抽样，保证同类多样性（person 居多也能带上 dog/cat）
            data_list = random.Random(2026).sample(data_list,
                                                   self.max_samples)
        return data_list

    def filter_data(self):
        """剔除分割图全为背景(0) 的样本（防御空掩码/损坏 PNG）。"""
        if not self.filter_empty:
            return self.data_list
        import cv2
        keep = []
        for info in self.data_list:
            seg_path = info['seg_path']
            if not osp.isabs(seg_path):
                seg_path = osp.join(self.data_root, seg_path)
            seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
            if seg is None:
                continue
            if seg.max() > 0:  # 存在非背景像素（人/猫/狗）
                keep.append(info)
        print(f'[COCODynamicDataset] 过滤全背景样本: '
              f'{len(self.data_list)} -> {len(keep)}')
        return keep

    def get_data_info(self, index):
        """解析为管线输入 dict（img_path / seg_path / 在线映射）。"""
        info = self.data_list[index]
        img_prefix = self.data_prefix.get('img', '')
        if img_prefix:
            img_path = osp.join(img_prefix, info['img_path'])
        else:
            img_path = osp.join(self.data_root, info['img_path'])
        seg_path = info['seg_path']
        if not osp.isabs(seg_path):
            seg_path = osp.join(self.data_root, seg_path)
        return dict(
            img_path=img_path,
            seg_path=seg_path,
            img_shape=(int(info['height']), int(info['width'])),
            sample_idx=int(info['sample_idx']),
            seg_class_mapping=self._class_mapping,
            ignore_index=self.METAINFO['ignore_index'])


@DATASETS.register_module()
class ADE20KSegDataset(BaseDataset):
    """ADE20K(ADEChallengeData2016, 150类) -> SUNRGBD 静态 10 类语义分割数据集。

    用途：扩充 head0 静态障碍物分割的训练数据。ADE20K 原始标注为逐像素 150 类
    (Idx 1~150, 0=未标注, uint8)，通过类变量 `_class_mapping`(原始 ADE id ->
    SUNRGBD 静态 11 类 id 0~10) 在线映射；未列出的 id（室外/动态/小物件等）
    -> ignore_index(255)，不参与损失。

    数据由 projects/BEVOCC/tools/prepare_ade20k_seg.py 准备：
      - ade20k_infos.json：data_list 含 img_path / seg_path / split /
        mapped_ratio(映射像素占比) / 尺寸。
      - data_root='data/ade20k'（软链到 ADEChallengeData2016）。

    Args:
        ann_file (str): ade20k_infos.json 路径。
        pipeline (list[dict]): 数据管线（同 SUNRGBD 的 Load/Resize/Pack）。
        data_root (str): 数据根目录（默认 data/ade20k）。
        split (str): 'train' / 'val'。
        min_mapped_ratio (float): 只保留映射到静态 11 类像素占比 >= 该值的
            样本（过滤掉大量以室外/天空为主的图，避免纯 ignore 样本浪费）。
        test_mode (bool): 是否测试模式。
    """

    METAINFO = dict(
        classes=STATIC_CLASSES_10,
        palette=list(STATIC_PALETTE_10),
        seg_scheme=(
            'ADEChallengeData2016 150-class (Idx 1~150, 0=unlabeled) -> '
            'SUNRGBD static 10-class (0~9); hanging/person(13)->others(9); '
            'unmapped->ignore'),
        ignore_index=255,
        num_classes=10)

    # ADE20K 150 类原始 id -> 旧 11 类目标值(0~10)；LoadSeg 出口重映射为
    # 10 类(0~9)。未列出的 id（含 0、室外/天空/动态等）-> ignore(255)。
    # -> ignore_index(255)。映射原则与 SUNRGBDSegDataset._class_mapping 一致：
    # SUNRGBD 37 类覆盖到的概念沿用其 37->11 的归类（如 ceiling->wall、
    # curtain/blind->window、desk/countertop->cabinet、fixture->cabinet、
    # picture/mirror/poster->hanging 等），保证两数据源标签口径一致。
    _class_mapping = {
        # --- 结构面 ---
        1: 1,    # wall            -> wall
        4: 0,    # floor           -> floor
        6: 1,    # ceiling         -> wall
        9: 3,    # windowpane      -> window
        15: 2,   # door            -> door
        19: 3,   # curtain         -> window
        64: 3,   # blind           -> window
        59: 2,   # screen door     -> door
        29: 0,   # rug/carpet      -> floor
        # --- 壁挂/悬吊(hanging) ---
        23: 4,   # painting        -> hanging
        28: 4,   # mirror          -> hanging
        44: 4,   # signboard       -> hanging
        101: 4,  # poster          -> hanging
        145: 4,  # bulletin board  -> hanging
        # --- 桌椅床沙发 ---
        16: 5,   # table           -> table
        34: 5,   # desk            -> table
        57: 5,   # pool table      -> table
        65: 5,   # coffee table    -> table
        20: 6,   # chair           -> chair
        31: 6,   # armchair        -> chair
        76: 6,   # swivel chair    -> chair
        24: 7,   # sofa            -> sofa
        8: 8,    # bed             -> bed
        # --- 大件橱柜/家电/卫浴固定装置(大件静态结构) 归 cabinet ---
        11: 9,   # cabinet
        25: 9,   # shelf
        36: 9,   # wardrobe/closet
        38: 9,   # bathtub
        45: 9,   # chest of drawers
        46: 9,   # counter
        48: 9,   # sink
        50: 9,   # fireplace
        51: 9,   # refrigerator
        63: 9,   # bookcase
        66: 9,   # toilet
        71: 9,   # countertop
        72: 9,   # stove
        74: 9,   # kitchen island
        90: 9,   # television
        100: 9,  # buffet/sideboard
        108: 9,  # washer
        119: 9,  # oven
        125: 9,  # microwave
        130: 9,  # dishwasher
        147: 9,  # radiator
        # --- 其余静态小物件/可移动小物 -> others ---
        18: 10,  # plant
        37: 10,  # lamp(台灯)
        58: 10,  # pillow(枕头)
        42: 10,  # box
        68: 10,  # book
        82: 10,  # towel
        99: 10,  # bottle
        109: 10, # plaything/toy
        113: 10, # basket
        116: 10, # bag
        120: 10, # ball
        126: 10, # pot/flowerpot
        132: 10, # blanket
        138: 10, # tray
        143: 10, # plate
        # --- 人物：映射到 others(10)，给人区监督，避免无监督区导致推理不稳 ---
        13: 10,  # person -> others
        # --- 档1救援：常见可见室内小物/结构 -> others(10) ---
        139: 10, # ashcan 垃圾桶
        40: 10,  # cushion 靠垫
        70: 10,  # bench 长椅
        98: 10,  # ottoman 脚凳
        111: 10, # stool 凳
        32: 10,  # seat
        121: 10, # food
        83: 10,  # light
        86: 10,  # chandelier 吊灯
        135: 10, # sconce 壁灯
        136: 10, # vase
        148: 10, # glass
        149: 10, # clock
        140: 10, # fan
        93: 10,  # apparel/clothes
        133: 10, # sculpture
        150: 10, # flag
        112: 10, # barrel
        124: 10, # trade name
        94: 10,  # pole
        41: 10,  # base/pedestal
        # --- 档1救援：像电视的大件 -> cabinet(9) ---
        75: 9,   # computer
        131: 9,  # screen
        142: 9,  # crt screen
        144: 9,  # monitor
        # --- 档1救援：悬吊/覆盖类 -> hanging(4) ---
        87: 4,   # awning 遮阳篷
        107: 4,  # canopy 顶篷
    }

    def __init__(self,
                 ann_file,
                 pipeline=[],
                 data_root=None,
                 split='train',
                 min_mapped_ratio=0.1,
                 test_mode=False,
                 **kwargs):
        self.split = split
        self.min_mapped_ratio = min_mapped_ratio
        super().__init__(
            ann_file=ann_file,
            pipeline=pipeline,
            data_root=data_root,
            test_mode=test_mode,
            serialize_data=False,
            **kwargs)

    def load_data_list(self):
        """从 ade20k_infos.json 加载 data_list，并按 split 过滤。"""
        from mmengine.fileio import load
        data = load(self.ann_file)
        if isinstance(data, dict) and 'data_list' in data:
            data_list = data['data_list']
        else:
            data_list = list(data)
        if self.split:
            data_list = [
                info for info in data_list
                if info.get('split', '') == self.split
            ]
        return data_list

    def filter_data(self):
        """剔除映射到静态 11 类像素占比过低的样本（多为室外/天空主导图）。

        用预计算的 mapped_ratio（prepare 阶段统计）过滤，无需逐图读盘。
        """
        if not self.min_mapped_ratio:
            return self.data_list
        keep = [
            info for info in self.data_list
            if info.get('mapped_ratio', 0.0) >= self.min_mapped_ratio
        ]
        print(f'[ADE20KSegDataset][{self.split}] 按 mapped_ratio>='
              f'{self.min_mapped_ratio} 过滤: '
              f'{len(self.data_list)} -> {len(keep)}')
        return keep

    def get_data_info(self, index):
        """解析为管线输入 dict（img_path / seg_path / 在线映射）。"""
        info = self.data_list[index]
        img_path = osp.join(self.data_root, info['img_path'])
        seg_path = osp.join(self.data_root, info['seg_path'])
        return dict(
            img_path=img_path,
            seg_path=seg_path,
            img_shape=(int(info['height']), int(info['width'])),
            sample_idx=int(info.get('sample_idx', index)),
            seg_class_mapping=self._class_mapping,
            ignore_index=self.METAINFO['ignore_index'])


@DATASETS.register_module()
class ScanNetFramesSegDataset(BaseDataset):
    """ScanNet v2 frames_25k -> SUNRGBD 静态 11 类语义分割数据集。

    用途：扩充 head0 静态障碍物分割训练数据。ScanNet combined 41 类(原始
    像素值 0~40) 的 1~37 与 SUNRGBD seg37 **同源同号**，因此直接复用
    `SUNRGBDSegDataset._class_mapping` 映射到 SUNRGBD 静态 11 类(0~10)；
    person(31) 与 ScanNet other*(38/39/40) -> others(10)（常见可见，提供
    监督）；仅 0=未标注 -> ignore_index(255)。

    数据由 projects/BEVOCC/tools/prepare_scannet_frames.py 准备：
      - scannet_frames_infos.json：data_list 含 img_path(color/*.jpg 相对路径) /
        seg_path(label/*.png) / split / mapped_ratio / 尺寸。
      - data_root='data/scannet_frames_25k'（软链到
        /root/autodl-tmp/data/scannet_frames_25k/scannet_frames_25k）。

    Args:
        ann_file (str): scannet_frames_infos.json 路径。
        pipeline (list[dict]): 数据管线（同 SUNRGBD 的 Load/Resize/Pack）。
        data_root (str): 数据根目录（默认 data/scannet_frames_25k）。
        split (str): 'train' / 'val'。
        min_mapped_ratio (float): 只保留映射到静态 11 类像素占比 >= 该值的
            样本（与 ADE20K 一致）。
        test_mode (bool): 是否测试模式。
    """

    METAINFO = dict(
        classes=STATIC_CLASSES_10,
        palette=list(STATIC_PALETTE_10),
        seg_scheme=(
            'ScanNet combined 41-class (0~40) -> SUNRGBD static 10-class '
            '(0~9); person(31)/other(38~40)->others(9); 0->ignore'),
        ignore_index=255,
        num_classes=10)

    # ScanNet 1~37 与 SUNRGBD seg37 同号同义：直接复用 SUNRGBD 37-> 映射；
    # person(31) 与 ScanNet other*(38/39/40) -> others(10)（常见可见，
    # 提供监督，避免大面积 ignore 导致无监督）。
    _class_mapping = dict(SUNRGBDSegDataset._class_mapping)
    for _r in (31, 38, 39, 40):
        _class_mapping[_r] = 10

    def __init__(self,
                 ann_file,
                 pipeline=[],
                 data_root=None,
                 split='train',
                 min_mapped_ratio=0.1,
                 test_mode=False,
                 **kwargs):
        self.split = split
        self.min_mapped_ratio = min_mapped_ratio
        super().__init__(
            ann_file=ann_file,
            pipeline=pipeline,
            data_root=data_root,
            test_mode=test_mode,
            serialize_data=False,
            **kwargs)

    def load_data_list(self):
        """从 scannet_frames_infos.json 加载 data_list，并按 split 过滤。"""
        from mmengine.fileio import load
        data = load(self.ann_file)
        if isinstance(data, dict) and 'data_list' in data:
            data_list = data['data_list']
        else:
            data_list = list(data)
        if self.split:
            data_list = [
                info for info in data_list
                if info.get('split', '') == self.split
            ]
        return data_list

    def filter_data(self):
        """剔除映射到静态 11 类像素占比过低的样本（用预计算 mapped_ratio）。"""
        if not self.min_mapped_ratio:
            return self.data_list
        keep = [
            info for info in self.data_list
            if info.get('mapped_ratio', 0.0) >= self.min_mapped_ratio
        ]
        print(f'[ScanNetFramesSegDataset][{self.split}] 按 mapped_ratio>='
              f'{self.min_mapped_ratio} 过滤: '
              f'{len(self.data_list)} -> {len(keep)}')
        return keep

    def get_data_info(self, index):
        """解析为管线输入 dict（img_path / seg_path / 在线映射）。"""
        info = self.data_list[index]
        img_path = osp.join(self.data_root, info['img_path'])
        seg_path = osp.join(self.data_root, info['seg_path'])
        return dict(
            img_path=img_path,
            seg_path=seg_path,
            img_shape=(int(info['height']), int(info['width'])),
            sample_idx=int(info.get('sample_idx', index)),
            seg_class_mapping=self._class_mapping,
            ignore_index=self.METAINFO['ignore_index'])
