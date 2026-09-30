# BEVOCC/seg 多任务模型结构说明（lora.py vs aspp.py）

> 生成日期：2026-09-07　|　输入：单目 RGB `640×384×3`（`Det3DDataPreprocessor`，`pad_size_divisor=32`）
>
> 两份配置（对照实验，仅 **分割头** 不同）：
> - `bevocc_seg_sepheads_b32_24e_dataext_lora.py` —— 静态/动态用 `RGBSegHead`（静态头带 LoRA ctx 融合）
> - `bevocc_seg_sepheads_b32_24e_dataext_aspp.py` —— 静态/动态用 `ASPPHead`（stride8 空洞金字塔）
>
> 两者 **backbone / FPN / BEV head / 数据 / 训练设置完全一致**，金字塔都裁成 **S8/S16/S32**（无 S4）。

---

## 1. 共享 Backbone：MobileNetV2Ext

```text
img 640×384×3
  └─ MobileNetV2Ext (frozen=False, LeakyReLU(0.1), SyncBN, 预训练 init)
        out_indices=(2,3,6)  →  三档输出（只到 S32，去掉了 S4）
        ├─ idx2 = layer3   @stride 8   : 32ch   → 48×80
        ├─ idx3 = layer4   @stride 16  : 64ch   → 24×40
        └─ idx6 = layer7   @stride 32  : 320ch  → 12×20
```

| 指标 | 值 |
|---|---|
| 参数量 | 2.224 M |
| MACs | 1466.9 M（~2.93 GFLOPs） |

---

## 2. 共享 Neck：FPNExt（仅 top-down）

```text
lateral 1×1(→128ch) + 自粗到细 nearest 2× 上采样相加 + FPN 3×3
in_channels=[32,64,320] → out_channels=128，num_outs=3, start_level=0
  ├─ out0 = S8  : 128ch → 48×80   （= lateral S8 + ↑S16 + ↑S32，最细且带全金字塔上下文）
  ├─ out1 = S16 : 128ch → 24×40   （= lateral S16 + ↑S32）
  └─ out2 = S32 : 128ch → 12×20   （= lateral S32，最深/最全局，最粗）
```

| 指标 | 值 |
|---|---|
| 参数量 | 0.497 M |
| MACs | 776.6 M（~1.55 GFLOPs） |

> FPN 各层职责：**S8(out0)** 给两个分割头做 stride8 分类；**S16(out1)** 只给 lora 分割头做 aux 深监督（aspp 不用）；**S32(out2)** 专属 BEV 头（240 条射线 key），不参与分割。

---

## 3. 共享 Head2：BEVOCCHead（两配置完全一致）

```text
输入 out2 = S32 特征 12×20×128
  ├─ input_proj 1×1 → 128ch
  ├─ key/value：每个 S32 像素 = 1 个 key（共 12×20 = 240 条射线），
  │     加 LID 3D 位置编码（64 个深度 bin 反投影 → position_dim=3*64，
  │     position_encoder 1×1→512→1×1→128），key_padding_mask 关闭(方案 B)
  ├─ BEV query：可学习 Embedding 16×16=256 + 网格正弦位置 (16×16 归一化)
  ├─ BEVOCCTransformer（embed=128）
  │     ├─ num_heads = 8   （并行子空间，总 MACs 不变）
  │     └─ num_layers = 4  （每层：cross-attn 读证据 → self-attn BEV 格间传播 → FFN 512）
  ├─ out → (B,128,16,16) → bev_occ_decoder(3×3+ReLU+1×1, 11类) → 16×16 logits
  └─ bilinear 4× 上采样 → 64×64 输出（对齐 GT/评估；真实独立 token=256 ≈ key 数 240）
```

- 输出：`bev_occ_preds (B, 11, 64, 64)`（0~9 语义 + 10=unknown）
- loss：`CrossEntropyLoss(ignore=-100, class_weight 含 unknown=0.04)`
- query=16×16=256 与 key=240 同量级（不再 4× 冗余）；`bev_out 64×64` 为插值对齐。

| 指标 | 值 |
|---|---|
| 参数量 | 1.421 M |
| MACs | 477.7 M（~0.96 GFLOPs） |

---

## 4A. lora.py —— 分割头 = RGBSegHead（静态带 LoRA ctx 融合）

### head0 静态障碍物（10 类 0~9：floor..others）— 数据源 SUNRGBD/ADE20K/scannet_frames

```text
输入 out0 = S8 特征 48×80×128
  ├─ [LoRA ctx_fuse r=64, 仅静态头] S16(out1) → S8(out0)：
  │     低秩 adapter(1×1:128→64→ReLU→1×1:64→128) → nearest 2× → 残差加到 out0
  ├─ input_proj 1×1 → 128
  ├─ seg_head = 3×3 Conv + BN + ReLU + Dropout + 1×1 Conv(→10)
  ├─ seg_preds (B,10,48,80)  ── loss/predict 时 bilinear ↑ → 96×160（GT 尺度）
  └─ aux（训练用，S16 out1 上挂一个轻量头）→ 24×40，GT nearest ↓ 对齐
        loss = CE(class_weight 加权) + Dice  ｜  aux 权重 0.5
```

- `loss_seg = {loss_seg(CE+Dice), loss_aux_s16}`
- ctx 链：`max(aux=1) → seg_level=0` = S16→S8（单段）

### head1 动态障碍物（4 类 0~3：bg/person/cat/dog）— 数据源 COCO

```text
同 RGBSegHead，seg_level=0(S8)、aux=(1,)(S16)；不开 ctx_fuse（与静态对照）
num_classes=4；背景=0 为可学习真类，ignore=255 只忽略 letterbox pad
loss = CE(class_weight=[0.5,1,4,4]) + Dice  ｜  aux 权重 0.5
```

| head | 类型 | 分类尺度 | 参数量(M) | MACs(M) |
|---|---|---|---|---|
| head0 静态 | RGBSegHead + LoRA ctx(r64) + aux S16 | S8 (48×80) | 0.331 | 649.8 |
| head1 动态 | RGBSegHead + aux S16 | S8 (48×80) | 0.313 | 631.1 |
| head2 BEV | BEVOCCHead (query16/8h/4l) | S32 | 1.421 | 477.7 |

- 网络总计：**4.786 M 参数，约 4002 M MACs（~8.00 GFLOPs）**

---

## 4B. aspp.py —— 分割头 = ASPPHead（stride8 空洞金字塔）

### head0 静态障碍物（10 类）— 数据源同上

```text
输入 out0 = S8 特征 48×80×128（in_index=0）
  ├─ ASPP：
  │    ├─ image_pool 分支（全局平均池化→1×1→bilinear 回 48×80）＝整图上下文
  │    ├─ 空洞分支 dilation=1 → 1×1 conv
  │    ├─ 空洞分支 dilation=6/12 → 3×3 conv (pad=dilation)   ← @S8 采样 ±96px
  │    └─ 4 路 concat → 1×1 降维
  ├─ bottleneck 3×3(BN) → ReLU → Dropout2d(0.1)
  ├─ conv_seg 1×1 → 10 类
  └─ seg_preds (B,10,48,80)  ── loss/predict bilinear ↑ → 96×160（GT 尺度）
       loss = CrossEntropyLoss(ignore=255)   （无 class_weight、无 Dice、无 aux）
```

### head1 动态障碍物（4 类）— 数据源 COCO

```text
同 ASPPHead，in_index=0(S8)、channels=64、dilations=(1,6,12)、image_pool
loss = CrossEntropyLoss(ignore=255)（无 cat/dog ×4 补偿、无 Dice）
```

| head | 类型 | 分类尺度 | 参数量(M) | MACs(M) |
|---|---|---|---|---|
| head0 静态 | ASPPHead (ch64, d1/6/12, image_pool) | S8 (48×80) | 0.313 | 1166.4 |
| head1 动态 | ASPPHead (ch64, d1/6/12, image_pool) | S8 (48×80) | 0.312 | 1164.9 |
| head2 BEV | BEVOCCHead (query16/8h/4l) | S32 | 1.421 | 477.7 |

- 网络总计：**4.767 M 参数，约 5053 M MACs（~10.11 GFLOPs）**

---

## 5. 数据流与头激活（两配置相同）

```text
5 路训练源 (BalanceConcatDataset, repeat_factors=[3,1,1,2,1])
  SUNRGBD(flag0)/ADE20K(flag3)/scannet_frames(flag4)  → head0 静态
  COCO(flag1)                                         → head1 动态
  ScanNetBEV(flag2)                                   → head2 BEV
dataset_head_map = [[0],[1],[2],[0],[0]]
```

---

## 6. 两网络对照（同 ep 同数据，方便对比结论）

| 维度 | lora.py | aspp.py |
|---|---|---|
| 静态/动态分割头 | RGBSegHead：1×1+3×3 局部小 conv | ASPPHead：全局池化+3 路空洞(6/12) |
| 全局/大上下文 | 靠 LoRA ctx(S16→S8) 残差融合给静态头 | 靠 image_pool + dilation=12（@S8 ≈ ±96px）内建 |
| 深监督 aux | 有（S16，0.5） | 无 |
| 分割 loss | CE(class_weight) + Dice | 仅 CE（无加权/无 Dice） |
| 参数 / MACs | 4.786 M / ~4.00 G | 4.767 M / ~5.05 G |
| BEV 头 | 相同（S32 + query16/8h/4l → 64×64） | 相同 |
| ckpt 保留 | max_keep_ckpts=8（ep6~ep24 全留） | max_keep_ckpts=8 |

> **对照注意**：aspp 与 lora 的差异不只是"头架构"——aspp 还少了 Dice/加权/aux。若想只看"ASPP 空洞上下文 vs LoRA 局部头"的架构效果，二者 loss 并不对称（aspp 的 CE 无 class_weight、无 Dice、无 aux），比较结论需意识到这一混杂。
