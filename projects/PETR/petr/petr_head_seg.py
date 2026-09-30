# ------------------------------------------------------------------------
# Copyright (c) 2022 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------
# PETR 3D 车道线 / BEVSeg 头（PETRHead_seg）的 mmdet3d 1.x / mmengine 移植版。
# 由旧版 projects/mmdet3d_plugin/models/dense_heads/petr_head_seg.py 适配而来：
#   - 注册表改为 mmdet3d.registry.MODELS / TASK_UTILS
#   - img_metas 使用 mmdet3d 1.x 的 2 元组 img_shape / pad_shape
#   - reference_points_lane 改为非持久 buffer（不再硬编码 .cuda()，可随 .to() 移动）
#   - 保留前向（forward）路径用于 ONNX 导出；训练相关 loss 未移植（导出不需要）。
# ------------------------------------------------------------------------
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import Conv2d, Linear
from mmdet.models.layers.transformer import inverse_sigmoid

from mmdet3d.registry import MODELS, TASK_UTILS


def pos2posemb2d(pos, num_pos_feats=128, temperature=10000):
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


class SELayer(nn.Module):

    def __init__(self, channels, act_layer=nn.ReLU, gate_layer=nn.Sigmoid):
        super().__init__()
        self.conv_reduce = nn.Conv2d(channels, channels, 1, bias=True)
        self.act1 = act_layer()
        self.conv_expand = nn.Conv2d(channels, channels, 1, bias=True)
        self.gate = gate_layer()

    def forward(self, x, x_se):
        x_se = self.conv_reduce(x_se)
        x_se = self.act1(x_se)
        x_se = self.conv_expand(x_se)
        return x * self.gate(x_se)


class DecoderBlock(nn.Module):

    def __init__(self, in_channels, out_channels, skip_dim, residual, factor):
        super().__init__()
        dim = out_channels // factor
        self.conv = nn.Sequential(
            # RKNN 2.3.2 (RK3588) 的 NPU 编译器不支持 align_corners 坐标模式的
            # bilinear Resize（无论 scales/sizes 都会回退 CPU，实测 ~68ms）。
            # 改为 align_corners=False（ONNX 导出为 half_pixel）后 Resize 可上 NPU，
            # 与 torch 对齐校验仍通过，仅上采样采样坐标有微小差异。
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_channels, dim, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, out_channels, 1, padding=0, bias=False),
        )
        if residual:
            self.up = nn.Conv2d(skip_dim, out_channels, 1)
        else:
            self.up = None
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, skip):
        x = self.conv(x)
        if self.up is not None:
            up = self.up(skip)
            up = F.interpolate(up, x.shape[-2:])
            x = x + up
        return self.relu(x)


class Decoder(nn.Module):

    def __init__(self, dim, blocks, out_dim, residual=True, factor=2):
        super().__init__()
        layers = list()
        channels = dim
        for out_channels in blocks:
            layer = DecoderBlock(channels, out_channels, dim, residual, factor)
            layers.append(layer)
            channels = out_channels
        self.layers = nn.Sequential(*layers)
        self.out_channels = channels
        self.to_logits = nn.Sequential(
            nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1,
                      bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.out_channels, out_dim, 1))

    def forward(self, x):
        y = x
        for layer in self.layers:
            y = layer(y, x)
        y = self.to_logits(y)
        return y


@MODELS.register_module()
class PETRHead_seg(nn.Module):
    """PETR 3D 车道线/BEVSeg 检测头（mmdet3d 1.x 移植版）。

    前向输出：
        all_lane_preds (Tensor): 车道线分割预测，
            shape [num_dec, B, 3, lane_map_size * lane_map_size]，
            3 通道对应 dri / lan / vie 三类车道。
    仅移植 ONNX 导出所需的前向路径；训练 loss 未移植（调用会抛错）。
    """

    def __init__(self,
                 num_classes,
                 in_channels,
                 embed_dims=256,
                 num_query=900,
                 num_lane=625,
                 blocks=[256, 256, 128],
                 LID=True,
                 with_position=True,
                 with_multiview=True,
                 with_se=True,
                 with_time=True,
                 with_multi=False,
                 with_detach=False,
                 position_level=0,
                 depth_step=0.8,
                 depth_num=64,
                 depth_start=1,
                 position_range=[-61.2, -61.2, -10.0, 61.2, 61.2, 10.0],
                 transformer_lane=None,
                 positional_encoding=dict(
                     type='SinePositionalEncoding3D',
                     num_feats=128,
                     normalize=True),
                 lane_map_size=200,
                 loss_dri=None,
                 loss_lan=None,
                 loss_veh=None,
                 **kwargs):
        super().__init__()
        self.num_query = num_query
        self.num_lane = num_lane
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.blocks = blocks
        self.embed_dims = embed_dims
        self.depth_step = depth_step
        self.depth_num = depth_num
        self.position_dim = 3 * self.depth_num
        self.position_range = position_range
        self.LID = LID
        self.depth_start = depth_start
        self.position_level = position_level
        self.with_position = with_position
        self.with_multiview = with_multiview
        self.with_multi = with_multi
        self.with_se = with_se
        self.with_time = with_time
        self.with_detach = with_detach
        self.num_pred = 6
        self.lane_map_size = lane_map_size  # BEV 车道图边长（如 200 或 100）
        self.positional_encoding = TASK_UTILS.build(positional_encoding)
        assert transformer_lane is not None, 'transformer_lane is required'
        self.transformer_lane = MODELS.build(transformer_lane)
        # 车道分割损失（dri=可行驶区, lan=车道线/路沿, vie=车辆），默认 FocalLoss
        _default_loss = dict(
            type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.5,
            loss_weight=2.0)
        self.loss_dri = MODELS.build(loss_dri or _default_loss)
        self.loss_lan = MODELS.build(loss_lan or _default_loss)
        self.loss_veh = MODELS.build(loss_veh or _default_loss)
        self._init_layers()

    def _init_layers(self):
        self.input_proj = Conv2d(
            self.in_channels, self.embed_dims, kernel_size=1)

        lane_branch_dri = Decoder(self.embed_dims, self.blocks, 1)
        lane_branch_lan = Decoder(self.embed_dims, self.blocks, 1)
        lane_branch_vie = Decoder(self.embed_dims, self.blocks, 1)
        self.lane_branches_dri = nn.ModuleList(
            [lane_branch_dri for _ in range(self.num_pred)])
        self.lane_branches_lan = nn.ModuleList(
            [lane_branch_lan for _ in range(self.num_pred)])
        self.lane_branches_vie = nn.ModuleList(
            [lane_branch_vie for _ in range(self.num_pred)])

        if self.with_multiview:
            self.adapt_pos3d = nn.Sequential(
                nn.Conv2d(self.embed_dims * 3 // 2, self.embed_dims * 4,
                          kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.Conv2d(self.embed_dims * 4, self.embed_dims,
                          kernel_size=1, stride=1, padding=0),
            )
        else:
            self.adapt_pos3d = nn.Sequential(
                nn.Conv2d(self.embed_dims, self.embed_dims,
                          kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.Conv2d(self.embed_dims, self.embed_dims,
                          kernel_size=1, stride=1, padding=0),
            )

        if self.with_position:
            self.position_encoder = nn.Sequential(
                nn.Conv2d(self.position_dim, self.embed_dims * 4,
                          kernel_size=1, stride=1, padding=0),
                nn.ReLU(),
                nn.Conv2d(self.embed_dims * 4, self.embed_dims,
                          kernel_size=1, stride=1, padding=0),
            )

        if self.with_se:
            self.se = SELayer(self.embed_dims)

        # 车道查询点：num_lane 个归一化网格点，注册为非持久 buffer
        nx = ny = round(math.sqrt(self.num_lane))
        x = (torch.arange(nx) + 0.5) / nx
        y = (torch.arange(ny) + 0.5) / ny
        xy = torch.meshgrid(x, y, indexing='ij')
        ref = torch.cat(
            [xy[0].reshape(-1)[..., None], xy[1].reshape(-1)[..., None]], -1)
        self.register_buffer('reference_points_lane', ref, persistent=False)

        self.query_embedding_lane = nn.Sequential(
            nn.Linear(self.embed_dims * 2 // 2, self.embed_dims),
            nn.ReLU(),
            nn.Linear(self.embed_dims, self.embed_dims),
        )

    def init_weights(self):
        """Initialize weights of the transformer head."""
        self.transformer_lane.init_weights()

    def position_embeding(self, img_feats, img_metas, masks=None):
        eps = 1e-5
        pad_h, pad_w = img_metas[0]['pad_shape']
        B, N, C, H, W = img_feats[self.position_level].shape
        coords_h = torch.arange(
            H, device=img_feats[0].device).float() * pad_h / H
        coords_w = torch.arange(
            W, device=img_feats[0].device).float() * pad_w / W

        if self.LID:
            index = torch.arange(
                start=0,
                end=self.depth_num,
                step=1,
                device=img_feats[0].device).float()
            index_1 = index + 1
            bin_size = (self.position_range[3] - self.depth_start) / (
                self.depth_num * (1 + self.depth_num))
            coords_d = self.depth_start + bin_size * index * index_1
        else:
            index = torch.arange(
                start=0,
                end=self.depth_num,
                step=1,
                device=img_feats[0].device).float()
            bin_size = (self.position_range[3] -
                        self.depth_start) / self.depth_num
            coords_d = self.depth_start + bin_size * index

        D = coords_d.shape[0]
        coords = torch.stack(
            torch.meshgrid([coords_w, coords_h, coords_d],
                           indexing='ij')).permute(1, 2, 3, 0)  # W, H, D, 3
        coords = torch.cat((coords, torch.ones_like(coords[..., :1])), -1)
        coords[..., :2] = coords[..., :2] * torch.maximum(
            coords[..., 2:3], torch.ones_like(coords[..., 2:3]) * eps)

        img2lidars = []
        for img_meta in img_metas:
            img2lidar = []
            for i in range(len(img_meta['lidar2img'])):
                img2lidar.append(np.linalg.inv(img_meta['lidar2img'][i]))
            img2lidars.append(np.asarray(img2lidar))
        img2lidars = np.asarray(img2lidars)
        img2lidars = coords.new_tensor(img2lidars)  # (B, N, 4, 4)

        coords = coords.view(1, 1, W, H, D, 4, 1).repeat(B, N, 1, 1, 1, 1, 1)
        img2lidars = img2lidars.view(B, N, 1, 1, 1, 4,
                                     4).repeat(1, 1, W, H, D, 1, 1)
        coords3d = torch.matmul(img2lidars, coords)[..., :3, 0]
        coords3d[..., 0:1] = (coords3d[..., 0:1] - self.position_range[0]) / (
            self.position_range[3] - self.position_range[0])
        coords3d[..., 1:2] = (coords3d[..., 1:2] - self.position_range[1]) / (
            self.position_range[4] - self.position_range[1])
        coords3d[..., 2:3] = (coords3d[..., 2:3] - self.position_range[2]) / (
            self.position_range[5] - self.position_range[2])

        coords_mask = (coords3d > 1.0) | (coords3d < 0.0)
        coords_mask = coords_mask.flatten(-2).sum(-1) > (D * 0.5)
        coords_mask = masks | coords_mask.permute(0, 1, 3, 2)
        coords3d = coords3d.permute(0, 1, 4, 5, 3,
                                    2).contiguous().view(B * N, -1, H, W)
        coords3d = inverse_sigmoid(coords3d)
        coords_position_embeding = self.position_encoder(coords3d)

        return coords_position_embeding.view(B, N, self.embed_dims, H,
                                             W), coords_mask

    def forward(self, mlvl_feats, img_metas):
        """Forward function.

        Args:
            mlvl_feats (list[Tensor]): 多尺度特征，每项 (B, N, C, H, W)。
            img_metas (list[dict]): 含 pad_shape / img_shape / lidar2img /
                timestamp（with_time 时）。
        Returns:
            dict: 'all_lane_preds' shape [num_dec, B, 3, lane_map_size^2]，
                  'enc_cls_scores' / 'enc_bbox_preds' 为 None。
        """
        x = mlvl_feats[self.position_level]
        batch_size, num_cams = x.size(0), x.size(1)

        if self.with_detach:
            current_frame = x[:, :6]
            past_frame = x[:, 6:]
            x = torch.cat([current_frame, past_frame.detach()], 1)

        input_img_h, input_img_w = img_metas[0]['pad_shape']
        masks = x.new_ones((batch_size, num_cams, input_img_h, input_img_w))
        for img_id in range(batch_size):
            for cam_id in range(num_cams):
                img_h, img_w = img_metas[img_id]['img_shape'][cam_id]
                masks[img_id, cam_id, :img_h, :img_w] = 0

        x = self.input_proj(x.flatten(0, 1))
        x = x.view(batch_size, num_cams, *x.shape[-3:])
        masks = F.interpolate(masks, size=x.shape[-2:]).to(torch.bool)

        if self.with_position:
            coords_position_embeding, _ = self.position_embeding(
                mlvl_feats, img_metas, masks)
            if self.with_se:
                coords_position_embeding = self.se(
                    coords_position_embeding.flatten(0, 1),
                    x.flatten(0, 1)).view(x.size())
            pos_embed = coords_position_embeding
            if self.with_multiview:
                sin_embed = self.positional_encoding(masks)
                sin_embed = self.adapt_pos3d(sin_embed.flatten(0,
                                                               1)).view(x.size())
                pos_embed = pos_embed + sin_embed
            else:
                pos_embeds = []
                for i in range(num_cams):
                    xy_embed = self.positional_encoding(masks[:, i, :, :])
                    pos_embeds.append(xy_embed.unsqueeze(1))
                sin_embed = torch.cat(pos_embeds, 1)
                sin_embed = self.adapt_pos3d(sin_embed.flatten(0,
                                                               1)).view(x.size())
                pos_embed = pos_embed + sin_embed
        else:
            if self.with_multiview:
                pos_embed = self.positional_encoding(masks)
                pos_embed = self.adapt_pos3d(pos_embed.flatten(0,
                                                               1)).view(x.size())
            else:
                pos_embeds = []
                for i in range(num_cams):
                    pos_embed = self.positional_encoding(masks[:, i, :, :])
                    pos_embeds.append(pos_embed.unsqueeze(1))
                pos_embed = torch.cat(pos_embeds, 1)

        query_lane = self.query_embedding_lane(
            pos2posemb2d(self.reference_points_lane,
                         num_pos_feats=self.embed_dims // 2))

        outs_dec_lane, _ = self.transformer_lane(
            x, masks, query_lane, pos_embed, self.lane_branches_dri)

        # ================================================================
        # 【数值保护说明 · RK3588/RKNN 部署】
        #   原版此处用 torch.nan_to_num(outs_dec_lane) 做防御性数值处理，
        #   但会导出 ONNX 算子 IsNaN / IsInf，RKNN-Toolkit2(2.3.2) 不支持。
        #   当前版本【已移除】nan_to_num：正常前向（真实权重+有效输入）
        #   不会产生 NaN/Inf，移除后 RKNN 可直接转换。
        #
        #   ★ 后续若推理出现 NaN/Inf 数值异常，按需取消下面任一种保护
        #     （都只用 RKNN 支持的常规算子，不会引入 IsNaN/IsInf）：
        #
        #   方式 1：只处理 ±Inf（clamp 对 Inf 有效）：
        #       outs_dec_lane = torch.clamp(outs_dec_lane, -1e9, 1e9)
        #
        #   方式 2：同时处理 NaN（x != x 检测 NaN → Equal+Not+Where）：
        #       outs_dec_lane = torch.where(
        #           outs_dec_lane != outs_dec_lane,
        #           torch.zeros_like(outs_dec_lane),
        #           outs_dec_lane)
        # ================================================================
        lane_queries = outs_dec_lane

        if self.with_time:
            time_stamps = []
            for img_meta in img_metas:
                time_stamps.append(np.asarray(img_meta['timestamp']))
            time_stamp = x.new_tensor(time_stamps)
            # 用运行时 num_cams 代替旧版硬编码的 6，兼容单目（N=1）导出
            time_stamp = time_stamp.view(batch_size, -1, num_cams)
            # 旧版此处计算但未使用（死代码），保留以对齐行为
            mean_time_stamp = (time_stamp[:, 1, :] -
                               time_stamp[:, 0, :]).mean(-1)

        # 旧版语义：B=1 时把 (B, num_lane, embed) 重排为 (1, nx, ny, embed)
        nx = ny = round(math.sqrt(self.num_lane))
        outputs_lanes = []
        for lvl in range(outs_dec_lane.shape[0]):
            lane_queries_lvl = lane_queries[lvl].view(
                1, nx, ny, -1).permute(0, 3, 1, 2)
            outputs_dri = self.lane_branches_dri[lvl](lane_queries_lvl)
            outputs_lan = self.lane_branches_lan[lvl](lane_queries_lvl)
            outputs_vie = self.lane_branches_vie[lvl](lane_queries_lvl)
            outputs_lane = torch.cat([outputs_dri, outputs_lan, outputs_vie],
                                     dim=1)
            outputs_lane = outputs_lane.view(
                -1, 3, self.lane_map_size * self.lane_map_size)
            outputs_lanes.append(outputs_lane)

        all_lane_preds = torch.stack(outputs_lanes)
        outs = {
            'all_lane_preds': all_lane_preds,
            'enc_cls_scores': None,
            'enc_bbox_preds': None,
        }
        return outs

    def loss_single(self, lane_preds, gt_lane_list, gt_bboxes_ignore_list=None):
        """单层 decoder 的车道分割损失（与旧版 megvii 实现一致）。

        Args:
            lane_preds (Tensor): (B, 3, lane_map_size^2)，B=1 训练。
            gt_lane_list (list[Tensor]): 与 batch 对齐的 GT 列表，每个元素
                (3, lane_map_size^2)，二值化+翻转后的目标（车道=0）。
        Returns:
            tuple[Tensor]: loss_dri, loss_lan, loss_veh。
        """
        lane_preds = lane_preds.squeeze(0)  # (3, N)
        lane_preds = lane_preds.view(3, -1, 1)
        labels = torch.ones_like(gt_lane_list[0][0])  # 全 1 权重
        loss_dri = self.loss_dri(
            lane_preds[0], gt_lane_list[0][0].long(), labels)
        loss_lan = self.loss_lan(
            lane_preds[1], gt_lane_list[0][1].long(), labels)
        loss_veh = self.loss_veh(
            lane_preds[2], gt_lane_list[0][2].long(), labels)
        loss_dri = torch.nan_to_num(loss_dri)
        loss_lan = torch.nan_to_num(loss_lan)
        loss_veh = torch.nan_to_num(loss_veh)
        return loss_dri, loss_lan, loss_veh

    def loss(self,
             gt_bboxes_list,
             gt_labels_list,
             preds_dicts,
             gt_lanes,
             gt_bboxes_ignore=None):
        """车道分割损失：对每个 decoder 层分别算 dri/lan/vie 三类 FocalLoss。

        Args:
            gt_bboxes_list / gt_labels_list: 检测 GT（本 head 不使用，兼容签名）。
            preds_dicts (dict): 含 'all_lane_preds'，shape
                [num_dec, B, 3, lane_map_size^2]。
            gt_lanes (list[Tensor]): 每个样本 (3, lane_map_size^2) 的翻转后 GT。
        Returns:
            dict[str, Tensor]: loss_dri/loss_lan/loss_veh + 各 decoder 层前缀。
        """
        all_lane_preds = preds_dicts['all_lane_preds']
        gt_lanes = [gt_lanes[0]]
        num_dec_layers = len(all_lane_preds)
        all_gt_lanes_list = [gt_lanes for _ in range(num_dec_layers)]

        losses_dri, losses_lan, losses_veh = [], [], []
        for lane_preds, gt_lane_list in zip(all_lane_preds,
                                            all_gt_lanes_list):
            ld, ll, lv = self.loss_single(lane_preds, gt_lane_list)
            losses_dri.append(ld)
            losses_lan.append(ll)
            losses_veh.append(lv)

        loss_dict = dict()
        # 最后一层 decoder 的损失（主损失）
        loss_dict['loss_dri'] = losses_dri[-1]
        loss_dict['loss_lan'] = losses_lan[-1]
        loss_dict['loss_veh'] = losses_veh[-1]
        # 中间层 decoder 损失（辅助损失）
        num_dec_layer = 0
        for loss_dri_i, loss_lan_i, loss_veh_i in zip(
                losses_dri[:-1], losses_lan[:-1], losses_veh[:-1]):
            loss_dict[f'd{num_dec_layer}.loss_dri'] = loss_dri_i
            loss_dict[f'd{num_dec_layer}.loss_lan'] = loss_lan_i
            loss_dict[f'd{num_dec_layer}.loss_veh'] = loss_veh_i
            num_dec_layer += 1
        return loss_dict

    loss_by_feat = loss

    def get_bboxes(self, *args, **kwargs):
        # BEVSeg 推理不走 bbox 解码；eval 用 predict 里对 all_lane_preds 阈值化
        raise NotImplementedError(
            'PETRHead_seg.get_bboxes 未实现（eval 用 predict 的 lane 输出）')
