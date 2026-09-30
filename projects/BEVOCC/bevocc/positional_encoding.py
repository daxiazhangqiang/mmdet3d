# ------------------------------------------------------------------------
# BEVOCC 位置编码工具（与 PETR 项目解耦，独立实现）
#   - pos2posemb2d / pos2posemb3d : 正弦位置编码（固定，无参数）
#   - SinePositionalEncoding3D    : 3D 正弦位置编码（固定）
# ------------------------------------------------------------------------
import math

import torch


def pos2posemb2d(pos, num_pos_feats=64, temperature=10000):
    """将 2D 归一化坐标编码为正弦位置向量（xy 拼接）。

    Args:
        pos (Tensor): 归一化坐标，shape (N, 2)（x, y，值域约 [0,1]）。
        num_pos_feats (int): 每个维度编码通道数，输出通道 = 2 * num_pos_feats。
        temperature (int): 正弦频率温度。

    Returns:
        Tensor: 位置编码，shape (N, 2 * num_pos_feats)。
    """
    scale = 2 * math.pi
    pos = pos * scale
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=pos.device)
    dim_t = temperature**(2 * (dim_t // 2) / num_pos_feats)
    pos_x = pos[..., 0, None] / dim_t
    pos_y = pos[..., 1, None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()),
                        dim=-1).flatten(-2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()),
                        dim=-1).flatten(-2)
    posemb = torch.cat((pos_y, pos_x), dim=-1)
    return posemb


def pos2posemb3d(pos, num_pos_feats=128, temperature=10000):
    """将 3D 归一化坐标编码为正弦位置向量（yzx 拼接）。

    Args:
        pos (Tensor): 归一化坐标，shape (N, 3)（x, y, z）。
        num_pos_feats (int): 每个维度编码通道数，输出通道 = 3 * num_pos_feats。
        temperature (int): 正弦频率温度。

    Returns:
        Tensor: 位置编码，shape (N, 3 * num_pos_feats)。
    """
    scale = 2 * math.pi
    pos = pos * scale
    dim_t = torch.arange(num_pos_feats, dtype=torch.float32, device=pos.device)
    dim_t = temperature**(2 * (dim_t // 2) / num_pos_feats)
    pos_x = pos[..., 0, None] / dim_t
    pos_y = pos[..., 1, None] / dim_t
    pos_z = pos[..., 2, None] / dim_t
    pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()),
                        dim=-1).flatten(-2)
    pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()),
                        dim=-1).flatten(-2)
    pos_z = torch.stack((pos_z[..., 0::2].sin(), pos_z[..., 1::2].cos()),
                        dim=-1).flatten(-2)
    posemb = torch.cat((pos_y, pos_x, pos_z), dim=-1)
    return posemb


@torch.no_grad()
def sine_positional_encoding_3d(mask, num_feats, temperature=10000,
                                normalize=True, scale=2 * math.pi, eps=1e-6,
                                offset=0.):
    """对 (B, N, H, W) 掩码生成 3D 正弦位置编码。

    Args:
        mask (Tensor): 掩码，shape (B, N, H, W)，非 0 为忽略/填充区。
        num_feats (int): 每个维度编码通道数，输出通道 = 3 * num_feats。
        temperature (int): 正弦频率温度。

    Returns:
        Tensor: 位置编码，shape (B, N, 3 * num_feats, H, W)。
    """
    mask = mask.to(torch.int)
    not_mask = 1 - mask
    n_embed = not_mask.cumsum(1, dtype=torch.float32)
    y_embed = not_mask.cumsum(2, dtype=torch.float32)
    x_embed = not_mask.cumsum(3, dtype=torch.float32)
    if normalize:
        n_embed = (n_embed + offset) / (n_embed[:, -1:, :, :] + eps) * scale
        y_embed = (y_embed + offset) / (y_embed[:, :, -1:, :] + eps) * scale
        x_embed = (x_embed + offset) / (x_embed[:, :, :, -1:] + eps) * scale
    dim_t = torch.arange(num_feats, dtype=torch.float32, device=mask.device)
    dim_t = temperature**(2 * (dim_t // 2) / num_feats)
    pos_n = n_embed[:, :, :, :, None] / dim_t
    pos_x = x_embed[:, :, :, :, None] / dim_t
    pos_y = y_embed[:, :, :, :, None] / dim_t
    B, N, H, W = mask.size()
    pos_n = torch.stack(
        (pos_n[:, :, :, :, 0::2].sin(), pos_n[:, :, :, :, 1::2].cos()),
        dim=4).view(B, N, H, W, -1)
    pos_x = torch.stack(
        (pos_x[:, :, :, :, 0::2].sin(), pos_x[:, :, :, :, 1::2].cos()),
        dim=4).view(B, N, H, W, -1)
    pos_y = torch.stack(
        (pos_y[:, :, :, :, 0::2].sin(), pos_y[:, :, :, :, 1::2].cos()),
        dim=4).view(B, N, H, W, -1)
    pos = torch.cat((pos_n, pos_y, pos_x), dim=4).permute(0, 1, 4, 2, 3)
    return pos
