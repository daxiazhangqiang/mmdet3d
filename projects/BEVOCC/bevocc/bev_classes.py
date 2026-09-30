# ------------------------------------------------------------------------
# BEVOCC 类别定义（2026-08 定版：类别缩减）
#
# 原 OccScanNet 12 类（ISO12）在 BEV 2D OCC 任务下做语义合并：
#   - empty(0) + floor(2) -> floor   （BEV 视角下 empty 无意义，都是可通行地面）
#   - ceiling(1) + wall(3) -> wall    （GT 是 2m 以下，ceiling 极少，并入 wall）
#   其余类别保留；最终 floor 放到 index=0。
#
# 新类别（10 类，index 0 起）：
#   floor, wall, window, chair, bed, sofa, table, tvs, furn, objs
#
# 标签映射：旧 12 类(0~11) + unknown(255) -> 新 10 类(0~9) + unknown(255)。
# 训练 / 评测 / 可视化统一走此映射，保证 GT、模型输出、指标同口径。
# ------------------------------------------------------------------------
import numpy as np

BEVOCC_NUM_CLASSES = 10

BEVOCC_CLASSES = (
    'floor', 'wall', 'window', 'chair', 'bed', 'sofa', 'table', 'tvs',
    'furn', 'objs')

# 新类别 RGB 配色：与 seg/dataset.py 里 SUNRGBDSegDataset.METAINFO 的
# palette 保持一致（floor/wall/window/chair/bed/sofa/table 直接取 SUNRGBD
# 同色；tvs/furn/objs 无对应类，取 SUNRGBD 家族色并保持可区分）。
BEVOCC_PALETTE = [
    (0, 160, 0),      # 0 floor   (SUNRGBD floor)
    (180, 255, 0),    # 1 wall    (亮黄绿, 原白叠加到白墙不可见)
    (0, 170, 220),    # 2 window  (SUNRGBD window)
    (220, 60, 60),    # 3 chair   (SUNRGBD chair)
    (120, 60, 200),   # 4 bed     (SUNRGBD bed)
    (200, 0, 160),    # 5 sofa    (SUNRGBD sofa)
    (255, 128, 0),    # 6 table   (SUNRGBD table)
    (30, 70, 200),    # 7 tvs     (SUNRGBD cabinet 蓝, tv 归 cabinet)
    (139, 90, 43),    # 8 furn    (SUNRGBD door 木棕, 家具木色)
    (255, 105, 180),  # 9 objs    (粉 = 静态障碍物 others/小目标同色)
]

# 旧 12 类 -> 新 10 类（255 保持 ignore，其余不在表内也按 ignore 处理）
_OLD2NEW = {
    0: 0,      # empty   -> floor
    1: 1,      # ceiling -> wall
    2: 0,      # floor   -> floor
    3: 1,      # wall    -> wall
    4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8, 11: 9,
    255: 255,
}
BEVOCC_LABEL_MAP = np.array([_OLD2NEW.get(i, 255) for i in range(256)],
                            dtype=np.int64)

# unknown 作为可学习类别时的约定（紧跟 10 个语义类之后，id=10）
BEVOCC_UNKNOWN_ID = 10
BEVOCC_UNKNOWN_NAME = 'unknown'
BEVOCC_UNKNOWN_COLOR = (150, 150, 150)  # 提亮后的灰(原 90 太暗叠加看不清)


def map_bev_labels(labels, unknown_to=255):
    """把旧 12 类标签数组（0~11 / 255）映射为新 10 类（0~9，floor=0）。

    Args:
        labels: 旧标签数组。
        unknown_to (int): unknown(255) 的目标 id。默认 255（保持 ignore）；
            传 10（或任意有效类 id）时把 unknown 映射为可学习类别，
            使其参与损失与评测。
    """
    out = BEVOCC_LABEL_MAP[np.asarray(labels, dtype=np.int64)]
    if unknown_to is not None and unknown_to != 255:
        out[out == 255] = int(unknown_to)
    return out


def bevocc_merge_matrix(old_num=12, new_num=10):
    """旧 N 类 -> 新 M 类的通道合并矩阵 M (new, old)，用于把旧 checkpoint 的
    BEVOCC head 输出层合并到新类别（empty+floor->floor, ceiling+wall->wall）。
    返回 torch.Tensor（float64）。
    """
    import torch
    M = torch.zeros(new_num, old_num, dtype=torch.float64)
    M[0, [0, 2]] = 1.0   # empty + floor -> floor
    M[1, [1, 3]] = 1.0   # ceiling + wall -> wall
    for old in range(4, old_num):   # 其余类别按原顺序平移
        M[old - 2, old] = 1.0
    return M
