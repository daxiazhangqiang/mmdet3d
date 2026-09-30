# ------------------------------------------------------------------------
# BEVOCC Transformer：BEV query 与图像特征的 cross-attention 解码器
#
# 设计（PETR 风格但独立实现，不依赖 projects.PETR）：
#   - BEV query（可学习内容 + 固定网格正弦位置）先做 self-attn（query 间通信），
#     再与"图像特征 + 3D 位置编码"的 key 做 cross-attn，最后 FFN。
#   - 使用 torch.nn.MultiheadAttention（batch_first=False, [seq, bs, dim]），
#     不依赖 mmcv 注册的 attention，便于后续按方案调整。
#   - 时序扩展预留：把历史帧图像拼到 N 维、query/key 增加时间位置即可。
# ------------------------------------------------------------------------
import torch
import torch.nn as nn

from mmengine.model import BaseModule
from mmdet3d.registry import MODELS


class _Layer(nn.Module):
    """单层：self-attn -> norm -> cross-attn -> norm -> ffn -> norm。"""

    def __init__(self, embed_dims, num_heads, ffn_channels, dropout):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dims, num_heads, dropout,
                                               batch_first=False)
        self.cross_attn = nn.MultiheadAttention(embed_dims, num_heads, dropout,
                                                batch_first=False)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dims, ffn_channels),
            nn.ReLU(inplace=True),
            nn.Linear(ffn_channels, embed_dims),
        )
        self.norm1 = nn.LayerNorm(embed_dims)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.norm3 = nn.LayerNorm(embed_dims)
        self.dropout = nn.Dropout(dropout)

    def forward(self,
                query,
                key,
                value,
                query_pos=None,
                key_pos=None,
                key_padding_mask=None):
        # cross-attn 先做（BEV query <- 图像特征；key 已含位置编码），
        # 让 query 先带上图像证据，随后的 self-attn 才是基于证据的
        # query↔query 通信（1 层也能获得，计算量/帧率与顺序无关）。
        q = query + query_pos if query_pos is not None else query
        k = key + key_pos if key_pos is not None else key
        tgt = self.cross_attn(q,
                              k,
                              value=value,
                              key_padding_mask=key_padding_mask)[0]
        query = self.norm2(query + self.dropout(tgt))
        # self-attn（BEV query 之间通信，此时已含图像证据）
        q = query + query_pos if query_pos is not None else query
        tgt = self.self_attn(q, q, value=query)[0]
        query = self.norm1(query + self.dropout(tgt))
        # FFN
        tgt = self.ffn(query)
        query = self.norm3(query + self.dropout(tgt))
        return query


@MODELS.register_module()
class BEVOCCTransformer(BaseModule):
    """BEV query <-> 图像特征 的 cross-attention 解码器（多层）。

    Args:
        embed_dims (int): 特征维度。
        num_heads (int): 注意力头数。
        num_layers (int): 解码器层数（粗略版默认 1）。
        ffn_channels (int): FFN 中间通道数。
        dropout (float): dropout 概率。
        init_cfg (dict, optional): 初始化配置。
    """

    def __init__(self,
                 embed_dims=128,
                 num_heads=4,
                 num_layers=1,
                 ffn_channels=512,
                 dropout=0.1,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.layers = nn.ModuleList([
            _Layer(embed_dims, num_heads, ffn_channels, dropout)
            for _ in range(num_layers)
        ])

    def forward(self,
                query,
                key,
                value,
                query_pos=None,
                key_pos=None,
                key_padding_mask=None):
        """前向。

        Args:
            query (Tensor): BEV query，shape (num_bev, bs, embed_dims)。
            key (Tensor): 图像 key（已含 3D 位置编码），shape (HW, bs, embed_dims)。
            value (Tensor): 图像 value，shape (HW, bs, embed_dims)。
            query_pos (Tensor, optional): query 位置，shape (num_bev, bs, embed_dims)。
            key_pos (Tensor, optional): key 位置（已在 key 中时传 None）。
            key_padding_mask (Tensor, optional): shape (bs, HW)，True=忽略该 key
                （keep_ratio 后 pad 区格子）。
        Returns:
            Tensor: 更新后的 query，shape (num_bev, bs, embed_dims)。
        """
        for layer in self.layers:
            query = layer(query, key, value, query_pos, key_pos,
                          key_padding_mask)
        return query
