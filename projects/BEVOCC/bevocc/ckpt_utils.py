# ------------------------------------------------------------------------
# BEVOCC checkpoint 工具：把旧 12 类 checkpoint 的 BEVOCC head 合并为新的
# 10 类后加载（用于类别缩减后直接评估旧权重，无需重新训练）。
#
# 旧 head 输出层 bbox_heads.1.bev_occ_decoder.2 是 (12,...)，新模型是
# (10,...)。用合并矩阵 M 把旧通道投影到新通道：
#   floor = empty + floor；wall = ceiling + wall；其余按原顺序平移。
# 其余参数（backbone/neck/seg head 等）正常加载。
# ------------------------------------------------------------------------
import torch

from .bev_classes import bevocc_merge_matrix

# BEVOCC head 输出层在 MultiHeadDetector 中的 state_dict 前缀
_BEVOCC_HEAD_PREFIXES = ('bbox_heads.1.bev_occ_decoder.2.',)


def load_ckpt_merge_bevocc(model, checkpoint, old_num=12, new_num=10):
    """加载旧类别 checkpoint 并把 BEVOCC head 输出层合并为 new_num 类。

    Args:
        model: 已按新类别构建的模型（BEVOCC head 输出 new_num 通道）。
        checkpoint (str): 权重路径（旧 old_num 类）。
        old_num (int): 旧类别数，默认 12。
        new_num (int): 新类别数，默认 10。

    Returns:
        bool: 是否实际发生了通道合并。
    """
    ck = torch.load(checkpoint, map_location='cpu')
    sd = ck.get('state_dict', ck)
    M = bevocc_merge_matrix(old_num, new_num)  # (new, old) float64
    merged = False
    for pfx in _BEVOCC_HEAD_PREFIXES:
        wk, bk = pfx + 'weight', pfx + 'bias'
        if wk in sd and sd[wk].shape[0] == old_num:
            w_old = sd[wk].reshape(old_num, -1).double()
            b_old = sd[bk].reshape(-1).double()
            sd[wk] = (M @ w_old).reshape(new_num, *sd[wk].shape[1:])
            sd[bk] = (M @ b_old)
            merged = True
            print(f'[merge] {wk}: {old_num} 通道 -> {new_num} 通道 已合并')
    model.load_state_dict(sd, strict=False)
    return merged
