# 实验记录（exp.md）

---

# aspp_bev 消融实验汇总（ep24 最后一次 val 的全部指标）

- 生成时间：2026-09-11 10:11:16
- 数据来源：各实验日志中 `Epoch(val) [24]` 那一行的完整输出
- 训练设置：24 epoch / val_interval=6 / lr=1e-3 / batch 32 / AdamW + accum 3 / 4×RTX4090；**唯一变量 = BEVOCC loss**
- 第一个 val(ep6) 与最后 val(ep24) 的推理对比图见 `zhangqiang/exps_tests/<实验名>/compare_ep6_ep24/`

## 实验定义

| 实验 | config | 相对基线的变化 |
|---|---|---|
| baseline (unknown=0.1) | `bevocc_seg_sepheads_b32_24e_dataext_aspp_bev.py` | 基线：BEV loss `class_weight` 末位(unknown)=0.1 |
| unknown=0.4 | `bevocc_seg_sepheads_b32_24e_dataext_aspp_bev0.4.py` | `class_weight` 末位 unknown 0.1 -> 0.4 |
| unknown=0.8 | `bevocc_seg_sepheads_b32_24e_dataext_aspp_bev0.8.py` | `class_weight` 末位 unknown 0.1 -> 0.8 |
| unknown=1.0 | `bevocc_seg_sepheads_b32_24e_dataext_aspp_bev1.0.py` | `class_weight` 末位 unknown 0.1 -> 1.0 |
| no_cw + w3.0 | `bevocc_seg_sepheads_b32_24e_dataext_aspp_bevno_3.py` | **删除整个 class_weight** + `head_loss_weight=[1,1,3.0]` |
| no_cw + w1.5 | `bevocc_seg_sepheads_b32_24e_dataext_aspp_bevno.py` | **删除整个 class_weight**，`head_loss_weight=[1,1,1.5]`（同基线） |

## 1. 汇总：各数据集 mIoU

| 实验 | SUNRGBD | COCO | BEVOCC | ADE | SCANFRAMES |
|---|---|---|---|---|---|
| baseline (unknown=0.1) | 0.5793 | 0.5755 | 0.4127 | 0.5133 | 0.5815 |
| unknown=0.4 | 0.5794 | 0.5796 | 0.4368 | 0.5142 | 0.5815 |
| unknown=0.8 | 0.5793 | 0.5693 | 0.4445 | 0.5189 | 0.5883 |
| unknown=1.0 | 0.5755 | 0.5766 | 0.4441 | 0.5212 | 0.5803 |
| no_cw + w3.0 | 0.5828 | 0.5906 | 0.4272 | 0.5173 | 0.5856 |
| no_cw + w1.5 | 0.5838 | 0.5704 | 0.4212 | 0.5239 | 0.5864 |

## 2. SUNRGBD（静态 seg，head0） — 逐类 IoU

| 实验 | mIoU | IoU_floor | IoU_wall | IoU_door | IoU_window | IoU_table | IoU_chair | IoU_sofa | IoU_bed | IoU_cabinet | IoU_others |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (unknown=0.1) | 0.5793 | 0.8343 | 0.7416 | 0.4026 | 0.5543 | 0.5894 | 0.6203 | 0.4961 | 0.6723 | 0.5329 | 0.3491 |
| unknown=0.4 | 0.5794 | 0.8370 | 0.7440 | 0.4104 | 0.5563 | 0.5931 | 0.6181 | 0.4730 | 0.6697 | 0.5407 | 0.3515 |
| unknown=0.8 | 0.5793 | 0.8339 | 0.7475 | 0.4183 | 0.5580 | 0.5878 | 0.6168 | 0.4751 | 0.6720 | 0.5324 | 0.3515 |
| unknown=1.0 | 0.5755 | 0.8296 | 0.7474 | 0.4068 | 0.5576 | 0.5910 | 0.6035 | 0.4773 | 0.6666 | 0.5305 | 0.3443 |
| no_cw + w3.0 | 0.5828 | 0.8354 | 0.7519 | 0.4183 | 0.5650 | 0.5898 | 0.6204 | 0.4903 | 0.6723 | 0.5326 | 0.3519 |
| no_cw + w1.5 | 0.5838 | 0.8377 | 0.7575 | 0.4216 | 0.5648 | 0.6053 | 0.6210 | 0.4692 | 0.6664 | 0.5405 | 0.3537 |

## 3. COCO（动态 seg，head1） — 逐类 IoU

| 实验 | mIoU | IoU_background | IoU_person | IoU_cat | IoU_dog |
|---|---|---|---|---|---|
| baseline (unknown=0.1) | 0.5755 | 0.9336 | 0.7125 | 0.5910 | 0.0647 |
| unknown=0.4 | 0.5796 | 0.9353 | 0.7193 | 0.5886 | 0.0753 |
| unknown=0.8 | 0.5693 | 0.9349 | 0.7165 | 0.5839 | 0.0421 |
| unknown=1.0 | 0.5766 | 0.9362 | 0.7245 | 0.5944 | 0.0514 |
| no_cw + w3.0 | 0.5906 | 0.9384 | 0.7329 | 0.5868 | 0.1044 |
| no_cw + w1.5 | 0.5704 | 0.9329 | 0.7115 | 0.5849 | 0.0524 |

## 4. BEVOCC（ScanNet BEV OCC，head2） — 逐类 IoU

| 实验 | bev_occ_miou | IoU_floor | IoU_wall | IoU_window | IoU_chair | IoU_bed | IoU_sofa | IoU_table | IoU_tvs | IoU_furn | IoU_objs | IoU_unknown |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (unknown=0.1) | 0.4127 | 0.5076 | 0.2217 | 0.1568 | 0.3970 | 0.5538 | 0.4884 | 0.4916 | 0.1569 | 0.3567 | 0.2939 | 0.9151 |
| unknown=0.4 | 0.4368 | 0.5679 | 0.2590 | 0.2037 | 0.3953 | 0.5741 | 0.5034 | 0.4927 | 0.1793 | 0.3892 | 0.2933 | 0.9469 |
| unknown=0.8 | 0.4445 | 0.5714 | 0.2712 | 0.2249 | 0.3937 | 0.5876 | 0.5074 | 0.4935 | 0.1940 | 0.3982 | 0.2953 | 0.9526 |
| unknown=1.0 | 0.4441 | 0.5735 | 0.2725 | 0.2223 | 0.3960 | 0.5902 | 0.5192 | 0.4955 | 0.1592 | 0.4007 | 0.3022 | 0.9535 |
| no_cw + w3.0 | 0.4272 | 0.6040 | 0.2503 | 0.1764 | 0.3735 | 0.5987 | 0.5374 | 0.4973 | 0.0635 | 0.3920 | 0.2514 | 0.9553 |
| no_cw + w1.5 | 0.4212 | 0.5995 | 0.2415 | 0.1546 | 0.3684 | 0.5930 | 0.5360 | 0.4880 | 0.0842 | 0.3800 | 0.2341 | 0.9542 |

## 5. ADE20K（静态 seg，head0） — 逐类 IoU

| 实验 | mIoU | IoU_floor | IoU_wall | IoU_door | IoU_window | IoU_table | IoU_chair | IoU_sofa | IoU_bed | IoU_cabinet | IoU_others |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (unknown=0.1) | 0.5133 | 0.7408 | 0.7638 | 0.2609 | 0.5405 | 0.4157 | 0.3778 | 0.4138 | 0.6302 | 0.4864 | 0.5034 |
| unknown=0.4 | 0.5142 | 0.7727 | 0.7543 | 0.2336 | 0.5340 | 0.4102 | 0.4140 | 0.4205 | 0.6181 | 0.4862 | 0.4987 |
| unknown=0.8 | 0.5189 | 0.7582 | 0.7653 | 0.2719 | 0.5609 | 0.4117 | 0.3880 | 0.4264 | 0.6357 | 0.4709 | 0.5000 |
| unknown=1.0 | 0.5212 | 0.7725 | 0.7597 | 0.2592 | 0.5527 | 0.4135 | 0.4092 | 0.4305 | 0.6425 | 0.4707 | 0.5014 |
| no_cw + w3.0 | 0.5173 | 0.7770 | 0.7672 | 0.2700 | 0.5499 | 0.3945 | 0.4093 | 0.4164 | 0.6224 | 0.4846 | 0.4812 |
| no_cw + w1.5 | 0.5239 | 0.7525 | 0.7682 | 0.2708 | 0.5585 | 0.4111 | 0.4075 | 0.4525 | 0.6458 | 0.4763 | 0.4963 |

## 6. scannet_frames_25k（静态 seg，head0） — 逐类 IoU

| 实验 | mIoU | IoU_floor | IoU_wall | IoU_door | IoU_window | IoU_table | IoU_chair | IoU_sofa | IoU_bed | IoU_cabinet | IoU_others |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (unknown=0.1) | 0.5815 | 0.8153 | 0.6641 | 0.4469 | 0.5100 | 0.6193 | 0.6123 | 0.6480 | 0.6453 | 0.5008 | 0.3533 |
| unknown=0.4 | 0.5815 | 0.8181 | 0.6656 | 0.4419 | 0.5023 | 0.6196 | 0.6107 | 0.6457 | 0.6514 | 0.5085 | 0.3511 |
| unknown=0.8 | 0.5883 | 0.8188 | 0.6744 | 0.4624 | 0.5027 | 0.6250 | 0.6174 | 0.6486 | 0.6564 | 0.5131 | 0.3639 |
| unknown=1.0 | 0.5803 | 0.8110 | 0.6696 | 0.4503 | 0.5038 | 0.6176 | 0.6090 | 0.6314 | 0.6515 | 0.5047 | 0.3541 |
| no_cw + w3.0 | 0.5856 | 0.8156 | 0.6798 | 0.4599 | 0.5129 | 0.6213 | 0.6106 | 0.6190 | 0.6563 | 0.5095 | 0.3706 |
| no_cw + w1.5 | 0.5864 | 0.8126 | 0.6851 | 0.4677 | 0.5223 | 0.6174 | 0.6105 | 0.6025 | 0.6598 | 0.5173 | 0.3686 |

## 附：原始日志行（便于校验/追溯）

### baseline (unknown=0.1)

```text
SUNRGBD/mIoU: 0.5793  SUNRGBD/IoU_floor: 0.8343  SUNRGBD/IoU_wall: 0.7416  SUNRGBD/IoU_door: 0.4026  SUNRGBD/IoU_window: 0.5543  SUNRGBD/IoU_table: 0.5894  SUNRGBD/IoU_chair: 0.6203  SUNRGBD/IoU_sofa: 0.4961  SUNRGBD/IoU_bed: 0.6723  SUNRGBD/IoU_cabinet: 0.5329  SUNRGBD/IoU_others: 0.3491
COCO/mIoU: 0.5755  COCO/IoU_background: 0.9336  COCO/IoU_person: 0.7125  COCO/IoU_cat: 0.591  COCO/IoU_dog: 0.0647
BEVOCC/bev_occ_miou: 0.4127  BEVOCC/IoU_floor: 0.5076  BEVOCC/IoU_wall: 0.2217  BEVOCC/IoU_window: 0.1568  BEVOCC/IoU_chair: 0.397  BEVOCC/IoU_bed: 0.5538  BEVOCC/IoU_sofa: 0.4884  BEVOCC/IoU_table: 0.4916  BEVOCC/IoU_tvs: 0.1569  BEVOCC/IoU_furn: 0.3567  BEVOCC/IoU_objs: 0.2939  BEVOCC/IoU_unknown: 0.9151
ADE/mIoU: 0.5133  ADE/IoU_floor: 0.7408  ADE/IoU_wall: 0.7638  ADE/IoU_door: 0.2609  ADE/IoU_window: 0.5405  ADE/IoU_table: 0.4157  ADE/IoU_chair: 0.3778  ADE/IoU_sofa: 0.4138  ADE/IoU_bed: 0.6302  ADE/IoU_cabinet: 0.4864  ADE/IoU_others: 0.5034
SCANFRAMES/mIoU: 0.5815  SCANFRAMES/IoU_floor: 0.8153  SCANFRAMES/IoU_wall: 0.6641  SCANFRAMES/IoU_door: 0.4469  SCANFRAMES/IoU_window: 0.51  SCANFRAMES/IoU_table: 0.6193  SCANFRAMES/IoU_chair: 0.6123  SCANFRAMES/IoU_sofa: 0.648  SCANFRAMES/IoU_bed: 0.6453  SCANFRAMES/IoU_cabinet: 0.5008  SCANFRAMES/IoU_others: 0.3533
```

### unknown=0.4

```text
SUNRGBD/mIoU: 0.5794  SUNRGBD/IoU_floor: 0.837  SUNRGBD/IoU_wall: 0.744  SUNRGBD/IoU_door: 0.4104  SUNRGBD/IoU_window: 0.5563  SUNRGBD/IoU_table: 0.5931  SUNRGBD/IoU_chair: 0.6181  SUNRGBD/IoU_sofa: 0.473  SUNRGBD/IoU_bed: 0.6697  SUNRGBD/IoU_cabinet: 0.5407  SUNRGBD/IoU_others: 0.3515
COCO/mIoU: 0.5796  COCO/IoU_background: 0.9353  COCO/IoU_person: 0.7193  COCO/IoU_cat: 0.5886  COCO/IoU_dog: 0.0753
BEVOCC/bev_occ_miou: 0.4368  BEVOCC/IoU_floor: 0.5679  BEVOCC/IoU_wall: 0.259  BEVOCC/IoU_window: 0.2037  BEVOCC/IoU_chair: 0.3953  BEVOCC/IoU_bed: 0.5741  BEVOCC/IoU_sofa: 0.5034  BEVOCC/IoU_table: 0.4927  BEVOCC/IoU_tvs: 0.1793  BEVOCC/IoU_furn: 0.3892  BEVOCC/IoU_objs: 0.2933  BEVOCC/IoU_unknown: 0.9469
ADE/mIoU: 0.5142  ADE/IoU_floor: 0.7727  ADE/IoU_wall: 0.7543  ADE/IoU_door: 0.2336  ADE/IoU_window: 0.534  ADE/IoU_table: 0.4102  ADE/IoU_chair: 0.414  ADE/IoU_sofa: 0.4205  ADE/IoU_bed: 0.6181  ADE/IoU_cabinet: 0.4862  ADE/IoU_others: 0.4987
SCANFRAMES/mIoU: 0.5815  SCANFRAMES/IoU_floor: 0.8181  SCANFRAMES/IoU_wall: 0.6656  SCANFRAMES/IoU_door: 0.4419  SCANFRAMES/IoU_window: 0.5023  SCANFRAMES/IoU_table: 0.6196  SCANFRAMES/IoU_chair: 0.6107  SCANFRAMES/IoU_sofa: 0.6457  SCANFRAMES/IoU_bed: 0.6514  SCANFRAMES/IoU_cabinet: 0.5085  SCANFRAMES/IoU_others: 0.3511
```

### unknown=0.8

```text
SUNRGBD/mIoU: 0.5793  SUNRGBD/IoU_floor: 0.8339  SUNRGBD/IoU_wall: 0.7475  SUNRGBD/IoU_door: 0.4183  SUNRGBD/IoU_window: 0.558  SUNRGBD/IoU_table: 0.5878  SUNRGBD/IoU_chair: 0.6168  SUNRGBD/IoU_sofa: 0.4751  SUNRGBD/IoU_bed: 0.672  SUNRGBD/IoU_cabinet: 0.5324  SUNRGBD/IoU_others: 0.3515
COCO/mIoU: 0.5693  COCO/IoU_background: 0.9349  COCO/IoU_person: 0.7165  COCO/IoU_cat: 0.5839  COCO/IoU_dog: 0.0421
BEVOCC/bev_occ_miou: 0.4445  BEVOCC/IoU_floor: 0.5714  BEVOCC/IoU_wall: 0.2712  BEVOCC/IoU_window: 0.2249  BEVOCC/IoU_chair: 0.3937  BEVOCC/IoU_bed: 0.5876  BEVOCC/IoU_sofa: 0.5074  BEVOCC/IoU_table: 0.4935  BEVOCC/IoU_tvs: 0.194  BEVOCC/IoU_furn: 0.3982  BEVOCC/IoU_objs: 0.2953  BEVOCC/IoU_unknown: 0.9526
ADE/mIoU: 0.5189  ADE/IoU_floor: 0.7582  ADE/IoU_wall: 0.7653  ADE/IoU_door: 0.2719  ADE/IoU_window: 0.5609  ADE/IoU_table: 0.4117  ADE/IoU_chair: 0.388  ADE/IoU_sofa: 0.4264  ADE/IoU_bed: 0.6357  ADE/IoU_cabinet: 0.4709  ADE/IoU_others: 0.5
SCANFRAMES/mIoU: 0.5883  SCANFRAMES/IoU_floor: 0.8188  SCANFRAMES/IoU_wall: 0.6744  SCANFRAMES/IoU_door: 0.4624  SCANFRAMES/IoU_window: 0.5027  SCANFRAMES/IoU_table: 0.625  SCANFRAMES/IoU_chair: 0.6174  SCANFRAMES/IoU_sofa: 0.6486  SCANFRAMES/IoU_bed: 0.6564  SCANFRAMES/IoU_cabinet: 0.5131  SCANFRAMES/IoU_others: 0.3639
```

### unknown=1.0

```text
SUNRGBD/mIoU: 0.5755  SUNRGBD/IoU_floor: 0.8296  SUNRGBD/IoU_wall: 0.7474  SUNRGBD/IoU_door: 0.4068  SUNRGBD/IoU_window: 0.5576  SUNRGBD/IoU_table: 0.591  SUNRGBD/IoU_chair: 0.6035  SUNRGBD/IoU_sofa: 0.4773  SUNRGBD/IoU_bed: 0.6666  SUNRGBD/IoU_cabinet: 0.5305  SUNRGBD/IoU_others: 0.3443
COCO/mIoU: 0.5766  COCO/IoU_background: 0.9362  COCO/IoU_person: 0.7245  COCO/IoU_cat: 0.5944  COCO/IoU_dog: 0.0514
BEVOCC/bev_occ_miou: 0.4441  BEVOCC/IoU_floor: 0.5735  BEVOCC/IoU_wall: 0.2725  BEVOCC/IoU_window: 0.2223  BEVOCC/IoU_chair: 0.396  BEVOCC/IoU_bed: 0.5902  BEVOCC/IoU_sofa: 0.5192  BEVOCC/IoU_table: 0.4955  BEVOCC/IoU_tvs: 0.1592  BEVOCC/IoU_furn: 0.4007  BEVOCC/IoU_objs: 0.3022  BEVOCC/IoU_unknown: 0.9535
ADE/mIoU: 0.5212  ADE/IoU_floor: 0.7725  ADE/IoU_wall: 0.7597  ADE/IoU_door: 0.2592  ADE/IoU_window: 0.5527  ADE/IoU_table: 0.4135  ADE/IoU_chair: 0.4092  ADE/IoU_sofa: 0.4305  ADE/IoU_bed: 0.6425  ADE/IoU_cabinet: 0.4707  ADE/IoU_others: 0.5014
SCANFRAMES/mIoU: 0.5803  SCANFRAMES/IoU_floor: 0.811  SCANFRAMES/IoU_wall: 0.6696  SCANFRAMES/IoU_door: 0.4503  SCANFRAMES/IoU_window: 0.5038  SCANFRAMES/IoU_table: 0.6176  SCANFRAMES/IoU_chair: 0.609  SCANFRAMES/IoU_sofa: 0.6314  SCANFRAMES/IoU_bed: 0.6515  SCANFRAMES/IoU_cabinet: 0.5047  SCANFRAMES/IoU_others: 0.3541
```

### no_cw + w3.0

```text
SUNRGBD/mIoU: 0.5828  SUNRGBD/IoU_floor: 0.8354  SUNRGBD/IoU_wall: 0.7519  SUNRGBD/IoU_door: 0.4183  SUNRGBD/IoU_window: 0.565  SUNRGBD/IoU_table: 0.5898  SUNRGBD/IoU_chair: 0.6204  SUNRGBD/IoU_sofa: 0.4903  SUNRGBD/IoU_bed: 0.6723  SUNRGBD/IoU_cabinet: 0.5326  SUNRGBD/IoU_others: 0.3519
COCO/mIoU: 0.5906  COCO/IoU_background: 0.9384  COCO/IoU_person: 0.7329  COCO/IoU_cat: 0.5868  COCO/IoU_dog: 0.1044
BEVOCC/bev_occ_miou: 0.4272  BEVOCC/IoU_floor: 0.604  BEVOCC/IoU_wall: 0.2503  BEVOCC/IoU_window: 0.1764  BEVOCC/IoU_chair: 0.3735  BEVOCC/IoU_bed: 0.5987  BEVOCC/IoU_sofa: 0.5374  BEVOCC/IoU_table: 0.4973  BEVOCC/IoU_tvs: 0.0635  BEVOCC/IoU_furn: 0.392  BEVOCC/IoU_objs: 0.2514  BEVOCC/IoU_unknown: 0.9553
ADE/mIoU: 0.5173  ADE/IoU_floor: 0.777  ADE/IoU_wall: 0.7672  ADE/IoU_door: 0.27  ADE/IoU_window: 0.5499  ADE/IoU_table: 0.3945  ADE/IoU_chair: 0.4093  ADE/IoU_sofa: 0.4164  ADE/IoU_bed: 0.6224  ADE/IoU_cabinet: 0.4846  ADE/IoU_others: 0.4812
SCANFRAMES/mIoU: 0.5856  SCANFRAMES/IoU_floor: 0.8156  SCANFRAMES/IoU_wall: 0.6798  SCANFRAMES/IoU_door: 0.4599  SCANFRAMES/IoU_window: 0.5129  SCANFRAMES/IoU_table: 0.6213  SCANFRAMES/IoU_chair: 0.6106  SCANFRAMES/IoU_sofa: 0.619  SCANFRAMES/IoU_bed: 0.6563  SCANFRAMES/IoU_cabinet: 0.5095  SCANFRAMES/IoU_others: 0.3706
```

### no_cw + w1.5

```text
SUNRGBD/mIoU: 0.5838  SUNRGBD/IoU_floor: 0.8377  SUNRGBD/IoU_wall: 0.7575  SUNRGBD/IoU_door: 0.4216  SUNRGBD/IoU_window: 0.5648  SUNRGBD/IoU_table: 0.6053  SUNRGBD/IoU_chair: 0.621  SUNRGBD/IoU_sofa: 0.4692  SUNRGBD/IoU_bed: 0.6664  SUNRGBD/IoU_cabinet: 0.5405  SUNRGBD/IoU_others: 0.3537
COCO/mIoU: 0.5704  COCO/IoU_background: 0.9329  COCO/IoU_person: 0.7115  COCO/IoU_cat: 0.5849  COCO/IoU_dog: 0.0524
BEVOCC/bev_occ_miou: 0.4212  BEVOCC/IoU_floor: 0.5995  BEVOCC/IoU_wall: 0.2415  BEVOCC/IoU_window: 0.1546  BEVOCC/IoU_chair: 0.3684  BEVOCC/IoU_bed: 0.593  BEVOCC/IoU_sofa: 0.536  BEVOCC/IoU_table: 0.488  BEVOCC/IoU_tvs: 0.0842  BEVOCC/IoU_furn: 0.38  BEVOCC/IoU_objs: 0.2341  BEVOCC/IoU_unknown: 0.9542
ADE/mIoU: 0.5239  ADE/IoU_floor: 0.7525  ADE/IoU_wall: 0.7682  ADE/IoU_door: 0.2708  ADE/IoU_window: 0.5585  ADE/IoU_table: 0.4111  ADE/IoU_chair: 0.4075  ADE/IoU_sofa: 0.4525  ADE/IoU_bed: 0.6458  ADE/IoU_cabinet: 0.4763  ADE/IoU_others: 0.4963
SCANFRAMES/mIoU: 0.5864  SCANFRAMES/IoU_floor: 0.8126  SCANFRAMES/IoU_wall: 0.6851  SCANFRAMES/IoU_door: 0.4677  SCANFRAMES/IoU_window: 0.5223  SCANFRAMES/IoU_table: 0.6174  SCANFRAMES/IoU_chair: 0.6105  SCANFRAMES/IoU_sofa: 0.6025  SCANFRAMES/IoU_bed: 0.6598  SCANFRAMES/IoU_cabinet: 0.5173  SCANFRAMES/IoU_others: 0.3686
```


---

# lossweight 消融实验汇总（ep24 最后一次 val 的全部指标）

- 生成时间：2026-09-11 19:39:58
- 数据来源：各实验日志中 `Epoch(val) [24]` 那一行的完整输出
- 训练设置：24 epoch / val_interval=6 / lr=1e-3 / batch 32 / AdamW + accum 3 / 4×RTX4090；**唯一变量 = BEV head 的 loss 权重**
- 本轮 3 个 config **均已删除 BEV loss 的 `class_weight`**，只调 `head_loss_weight[2]`
- 推理对比图：`zhangqiang/exps_tests/lossweight{1.0,2.0,4.0}/compare_ep6_ep24/`

## 实验定义

| 实验 | config | 相对基线的变化 |
|---|---|---|
| hw=1.0 | `bevocc_seg_sepheads_b32_24e_lossweight1.0.py` | `head_loss_weight=[1.0, 1.0, **1.0**]`（无 class_weight） |
| hw=2.0 | `bevocc_seg_sepheads_b32_24e_lossweight2.0.py` | `head_loss_weight=[1.0, 1.0, **2.0**]`（无 class_weight） |
| hw=4.0 | `bevocc_seg_sepheads_b32_24e_lossweight4.0.py` | `head_loss_weight=[1.0, 1.0, **4.0**]`（无 class_weight） |

## 1. 汇总：各数据集 mIoU

| 实验 | SUNRGBD | COCO | BEVOCC | ADE | SCANFRAMES |
|---|---|---|---|---|---|
| hw=1.0 | 0.5819 | 0.5769 | 0.4125 | 0.5244 | 0.5848 |
| hw=2.0 | 0.5777 | 0.5798 | 0.4232 | 0.5272 | 0.5839 |
| hw=4.0 | 0.5717 | 0.5740 | 0.4306 | 0.5206 | 0.5778 |

## 2. SUNRGBD（静态 seg，head0） — 逐类 IoU

| 实验 | mIoU | IoU_floor | IoU_wall | IoU_door | IoU_window | IoU_table | IoU_chair | IoU_sofa | IoU_bed | IoU_cabinet | IoU_others |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hw=1.0 | 0.5819 | 0.8336 | 0.7526 | 0.4182 | 0.5676 | 0.5963 | 0.6166 | 0.4814 | 0.6666 | 0.5454 | 0.3410 |
| hw=2.0 | 0.5777 | 0.8304 | 0.7497 | 0.4181 | 0.5561 | 0.5884 | 0.6162 | 0.4739 | 0.6753 | 0.5278 | 0.3415 |
| hw=4.0 | 0.5717 | 0.8321 | 0.7439 | 0.4054 | 0.5507 | 0.5828 | 0.6132 | 0.4656 | 0.6574 | 0.5213 | 0.3443 |

## 3. COCO（动态 seg，head1） — 逐类 IoU

| 实验 | mIoU | IoU_background | IoU_person | IoU_cat | IoU_dog |
|---|---|---|---|---|---|
| hw=1.0 | 0.5769 | 0.9311 | 0.7032 | 0.5961 | 0.0772 |
| hw=2.0 | 0.5798 | 0.9367 | 0.7240 | 0.5808 | 0.0778 |
| hw=4.0 | 0.5740 | 0.9357 | 0.7178 | 0.5622 | 0.0801 |

## 4. BEVOCC（ScanNet BEV OCC，head2） — 逐类 IoU

| 实验 | bev_occ_miou | IoU_floor | IoU_wall | IoU_window | IoU_chair | IoU_bed | IoU_sofa | IoU_table | IoU_tvs | IoU_furn | IoU_objs | IoU_unknown |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hw=1.0 | 0.4125 | 0.5949 | 0.2314 | 0.1571 | 0.3549 | 0.5860 | 0.5306 | 0.4824 | 0.0535 | 0.3766 | 0.2167 | 0.9529 |
| hw=2.0 | 0.4232 | 0.6019 | 0.2471 | 0.1642 | 0.3690 | 0.5963 | 0.5396 | 0.4916 | 0.0538 | 0.3897 | 0.2478 | 0.9546 |
| hw=4.0 | 0.4306 | 0.6044 | 0.2572 | 0.1817 | 0.3813 | 0.5988 | 0.5428 | 0.5023 | 0.0785 | 0.3976 | 0.2360 | 0.9557 |

## 5. ADE20K（静态 seg，head0） — 逐类 IoU

| 实验 | mIoU | IoU_floor | IoU_wall | IoU_door | IoU_window | IoU_table | IoU_chair | IoU_sofa | IoU_bed | IoU_cabinet | IoU_others |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hw=1.0 | 0.5244 | 0.7494 | 0.7619 | 0.2629 | 0.5535 | 0.4297 | 0.4117 | 0.4358 | 0.6468 | 0.5020 | 0.4901 |
| hw=2.0 | 0.5272 | 0.7852 | 0.7637 | 0.2793 | 0.5467 | 0.4126 | 0.4159 | 0.4551 | 0.6422 | 0.4722 | 0.4991 |
| hw=4.0 | 0.5206 | 0.7805 | 0.7593 | 0.2434 | 0.5546 | 0.3914 | 0.4178 | 0.4352 | 0.6380 | 0.4922 | 0.4933 |

## 6. scannet_frames_25k（静态 seg，head0） — 逐类 IoU

| 实验 | mIoU | IoU_floor | IoU_wall | IoU_door | IoU_window | IoU_table | IoU_chair | IoU_sofa | IoU_bed | IoU_cabinet | IoU_others |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hw=1.0 | 0.5848 | 0.8145 | 0.6756 | 0.4571 | 0.5078 | 0.6222 | 0.6125 | 0.6342 | 0.6642 | 0.5064 | 0.3532 |
| hw=2.0 | 0.5839 | 0.8128 | 0.6762 | 0.4572 | 0.5119 | 0.6206 | 0.6143 | 0.6214 | 0.6545 | 0.5099 | 0.3602 |
| hw=4.0 | 0.5778 | 0.8201 | 0.6668 | 0.4385 | 0.4905 | 0.6224 | 0.6102 | 0.6228 | 0.6407 | 0.5020 | 0.3643 |

## 7. 跨轮对照：class_weight vs loss weight（都是 ep24，BEV 头）

| 实验 | SUNRGBD | COCO | BEVOCC | ADE | SCANFRAMES |
|---|---|---|---|---|---|
| cw unknown=0.1 + hw1.5 *(上一轮)* | 0.5793 | 0.5755 | 0.4127 | 0.5133 | 0.5815 |
| cw unknown=0.4 + hw1.5 *(上一轮)* | 0.5794 | 0.5796 | 0.4368 | 0.5142 | 0.5815 |
| cw unknown=0.8 + hw1.5 *(上一轮)* | 0.5793 | 0.5693 | 0.4445 | 0.5189 | 0.5883 |
| cw unknown=1.0 + hw1.5 *(上一轮)* | 0.5755 | 0.5766 | 0.4441 | 0.5212 | 0.5803 |
| no cw + hw3.0 *(上一轮)* | 0.5828 | 0.5906 | 0.4272 | 0.5173 | 0.5856 |
| no cw + hw1.5 *(上一轮)* | 0.5838 | 0.5704 | 0.4212 | 0.5239 | 0.5864 |
| **hw=1.0** *(本轮)* | 0.5819 | 0.5769 | 0.4125 | 0.5244 | 0.5848 |
| **hw=2.0** *(本轮)* | 0.5777 | 0.5798 | 0.4232 | 0.5272 | 0.5839 |
| **hw=4.0** *(本轮)* | 0.5717 | 0.5740 | 0.4306 | 0.5206 | 0.5778 |

## 附：原始日志行（便于校验/追溯）

### hw=1.0

```text
SUNRGBD/mIoU: 0.5819  SUNRGBD/IoU_floor: 0.8336  SUNRGBD/IoU_wall: 0.7526  SUNRGBD/IoU_door: 0.4182  SUNRGBD/IoU_window: 0.5676  SUNRGBD/IoU_table: 0.5963  SUNRGBD/IoU_chair: 0.6166  SUNRGBD/IoU_sofa: 0.4814  SUNRGBD/IoU_bed: 0.6666  SUNRGBD/IoU_cabinet: 0.5454  SUNRGBD/IoU_others: 0.341
COCO/mIoU: 0.5769  COCO/IoU_background: 0.9311  COCO/IoU_person: 0.7032  COCO/IoU_cat: 0.5961  COCO/IoU_dog: 0.0772
BEVOCC/bev_occ_miou: 0.4125  BEVOCC/IoU_floor: 0.5949  BEVOCC/IoU_wall: 0.2314  BEVOCC/IoU_window: 0.1571  BEVOCC/IoU_chair: 0.3549  BEVOCC/IoU_bed: 0.586  BEVOCC/IoU_sofa: 0.5306  BEVOCC/IoU_table: 0.4824  BEVOCC/IoU_tvs: 0.0535  BEVOCC/IoU_furn: 0.3766  BEVOCC/IoU_objs: 0.2167  BEVOCC/IoU_unknown: 0.9529
ADE/mIoU: 0.5244  ADE/IoU_floor: 0.7494  ADE/IoU_wall: 0.7619  ADE/IoU_door: 0.2629  ADE/IoU_window: 0.5535  ADE/IoU_table: 0.4297  ADE/IoU_chair: 0.4117  ADE/IoU_sofa: 0.4358  ADE/IoU_bed: 0.6468  ADE/IoU_cabinet: 0.502  ADE/IoU_others: 0.4901
SCANFRAMES/mIoU: 0.5848  SCANFRAMES/IoU_floor: 0.8145  SCANFRAMES/IoU_wall: 0.6756  SCANFRAMES/IoU_door: 0.4571  SCANFRAMES/IoU_window: 0.5078  SCANFRAMES/IoU_table: 0.6222  SCANFRAMES/IoU_chair: 0.6125  SCANFRAMES/IoU_sofa: 0.6342  SCANFRAMES/IoU_bed: 0.6642  SCANFRAMES/IoU_cabinet: 0.5064  SCANFRAMES/IoU_others: 0.3532
```

### hw=2.0

```text
SUNRGBD/mIoU: 0.5777  SUNRGBD/IoU_floor: 0.8304  SUNRGBD/IoU_wall: 0.7497  SUNRGBD/IoU_door: 0.4181  SUNRGBD/IoU_window: 0.5561  SUNRGBD/IoU_table: 0.5884  SUNRGBD/IoU_chair: 0.6162  SUNRGBD/IoU_sofa: 0.4739  SUNRGBD/IoU_bed: 0.6753  SUNRGBD/IoU_cabinet: 0.5278  SUNRGBD/IoU_others: 0.3415
COCO/mIoU: 0.5798  COCO/IoU_background: 0.9367  COCO/IoU_person: 0.724  COCO/IoU_cat: 0.5808  COCO/IoU_dog: 0.0778
BEVOCC/bev_occ_miou: 0.4232  BEVOCC/IoU_floor: 0.6019  BEVOCC/IoU_wall: 0.2471  BEVOCC/IoU_window: 0.1642  BEVOCC/IoU_chair: 0.369  BEVOCC/IoU_bed: 0.5963  BEVOCC/IoU_sofa: 0.5396  BEVOCC/IoU_table: 0.4916  BEVOCC/IoU_tvs: 0.0538  BEVOCC/IoU_furn: 0.3897  BEVOCC/IoU_objs: 0.2478  BEVOCC/IoU_unknown: 0.9546
ADE/mIoU: 0.5272  ADE/IoU_floor: 0.7852  ADE/IoU_wall: 0.7637  ADE/IoU_door: 0.2793  ADE/IoU_window: 0.5467  ADE/IoU_table: 0.4126  ADE/IoU_chair: 0.4159  ADE/IoU_sofa: 0.4551  ADE/IoU_bed: 0.6422  ADE/IoU_cabinet: 0.4722  ADE/IoU_others: 0.4991
SCANFRAMES/mIoU: 0.5839  SCANFRAMES/IoU_floor: 0.8128  SCANFRAMES/IoU_wall: 0.6762  SCANFRAMES/IoU_door: 0.4572  SCANFRAMES/IoU_window: 0.5119  SCANFRAMES/IoU_table: 0.6206  SCANFRAMES/IoU_chair: 0.6143  SCANFRAMES/IoU_sofa: 0.6214  SCANFRAMES/IoU_bed: 0.6545  SCANFRAMES/IoU_cabinet: 0.5099  SCANFRAMES/IoU_others: 0.3602
```

### hw=4.0

```text
SUNRGBD/mIoU: 0.5717  SUNRGBD/IoU_floor: 0.8321  SUNRGBD/IoU_wall: 0.7439  SUNRGBD/IoU_door: 0.4054  SUNRGBD/IoU_window: 0.5507  SUNRGBD/IoU_table: 0.5828  SUNRGBD/IoU_chair: 0.6132  SUNRGBD/IoU_sofa: 0.4656  SUNRGBD/IoU_bed: 0.6574  SUNRGBD/IoU_cabinet: 0.5213  SUNRGBD/IoU_others: 0.3443
COCO/mIoU: 0.574  COCO/IoU_background: 0.9357  COCO/IoU_person: 0.7178  COCO/IoU_cat: 0.5622  COCO/IoU_dog: 0.0801
BEVOCC/bev_occ_miou: 0.4306  BEVOCC/IoU_floor: 0.6044  BEVOCC/IoU_wall: 0.2572  BEVOCC/IoU_window: 0.1817  BEVOCC/IoU_chair: 0.3813  BEVOCC/IoU_bed: 0.5988  BEVOCC/IoU_sofa: 0.5428  BEVOCC/IoU_table: 0.5023  BEVOCC/IoU_tvs: 0.0785  BEVOCC/IoU_furn: 0.3976  BEVOCC/IoU_objs: 0.236  BEVOCC/IoU_unknown: 0.9557
ADE/mIoU: 0.5206  ADE/IoU_floor: 0.7805  ADE/IoU_wall: 0.7593  ADE/IoU_door: 0.2434  ADE/IoU_window: 0.5546  ADE/IoU_table: 0.3914  ADE/IoU_chair: 0.4178  ADE/IoU_sofa: 0.4352  ADE/IoU_bed: 0.638  ADE/IoU_cabinet: 0.4922  ADE/IoU_others: 0.4933
SCANFRAMES/mIoU: 0.5778  SCANFRAMES/IoU_floor: 0.8201  SCANFRAMES/IoU_wall: 0.6668  SCANFRAMES/IoU_door: 0.4385  SCANFRAMES/IoU_window: 0.4905  SCANFRAMES/IoU_table: 0.6224  SCANFRAMES/IoU_chair: 0.6102  SCANFRAMES/IoU_sofa: 0.6228  SCANFRAMES/IoU_bed: 0.6407  SCANFRAMES/IoU_cabinet: 0.502  SCANFRAMES/IoU_others: 0.3643
```

