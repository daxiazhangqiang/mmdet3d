# OccScanNet (ISO) 3D voxel 盒子定义 —— 完整逻辑与核心思想

> 基于 `data/OccScanNet/generate_gt.py` 逐行分析 + 全量数据实证（65,519 帧）。

## 一、总体结论

ISO 的 3D voxel 空间 = **"相机锚定（水平）+ 重力/地面对齐（竖直）"的 ego-like 盒子**：

- **网格轴与世界系 XYZ 完全对齐**（右手系），只与 `voxel_origin` 存在平移关系
- **盒子水平中心**恒位于 **相机光轴前方 3.4m** 处点的 XY（恒定规则，实测误差 0.000m）
- **盒子 Z 原点强制贴地**（`voxel_origin.z = -0.05`），中心 Z 恒 1.39m，与相机高度无关
- 盒子 = **4.8 × 4.8 × 2.88 m**，网格 60×60×36，体素 0.08m

## 二、逐段代码逻辑

### 1. 基本参数
```python
height_belowfloor = -0.05
voxUnit = 0.08
voxSizeCam = np.array([60, 60, 60])   # 相机系意图盒子 60x60x60 (4.8m^3)
voxSize    = np.array([60, 60, 36])   # 实际世界系盒子 60x60x36 (4.8x4.8x2.88m)
```

### 2. 先在"相机系"定义盒子中心
```python
voxRangeExtremesCam = ...              # 相机系盒子: x[-2.4,2.4] y[-2.4,2.4] z[0,6.8]
voxOriginCam = np.mean(voxRangeExtremesCam, axis=1, keepdims=True)
# = [0, 0, 3.4]  → 相机系里盒子中心在光轴 z=3.4m
```

### 3. 转到世界系 + 减半尺寸 + **强制贴地**
```python
voxOriginWorld = extCam2World[:3,:3] @ voxOriginCam + extCam2World[:3,-1:]
#              = 相机位置 + 3.4 × 相机前向   (盒子中心的世界位置)
voxOriginWorld -= np.array([[2.4],[2.4],[1.44]])   # 中心 → 最小角
voxOriginWorld[2, 0] = height_belowfloor           # ★Z 强制 = -0.05 (贴地)
```

### 4. 沿"世界轴"生成网格点（关键：不是相机轴）
```python
xs = np.arange(voxOriginWorld[0,0], voxOriginWorld[0,0]+100*voxUnit, voxUnit)[:60]  # 世界X
ys = np.arange(voxOriginWorld[1,0], ...)[:60]                                        # 世界Y
zs = np.arange(voxOriginWorld[2,0], ...)[:36]                                        # 世界Z
gridPtsWorld = np.stack(meshgrid(xs,ys,zs))        # 世界系网格点
```

### 5. KDTree 从完整重建赋语义
```python
gridPtsLabel = np.zeros((N,))        # 初始全 0 = free
kdtree = KDTree(重建体素[:, :3])
dist, ind = kdtree.query(gridPtsWorld)
mask = dist <= voxUnit
gridPtsLabel[mask] = 重建体素[:, -1][ind[mask]]     # 最近邻取标签
```

### 6. 两个"收尾"重标注
```python
# ① 超出"语义包围盒"的列 → 255 (unknown)
g[mask_包围盒外] = 255
# ② 属于室内(inroom) 但投影不到当前图像 → 0 (free)
gridPtsWorld[~可投影到图像 & inroom, -1] = 0
```

## 三、关键性质（已实证）

| 性质 | 值 | 证据 |
|---|---|---|
| 网格轴 vs 世界轴 | 完全对齐（右手系） | `xs/ys/zs` 沿世界轴生成 |
| 盒子水平中心 | 相机光轴前 3.4m 的 XY | 3000 帧误差 0.000m |
| 盒子中心 Z | 恒 1.39m（贴地） | 全量恒 -0.05 原点 |
| 相机→盒子中心水平距离 | ~3.0m（均值，因相机俯视 3.4×cos pitch） | 实测均值 3.01m |
| 相机→盒子中心 3D 距离 | **非定值**（0.71~3.45m，随相机高度变） | 实测 |
| 盒子相对相机 | 几乎全在相机前方（98.4%） | 全量 |
| 视锥内重叠 | ~31%（全部）/ ~47.5%（1.5m 下） | 全量 |
| 若相机系对齐 | ~64.5% | 对照实验 |

## 四、核心思想

1. **为什么"相机锚定水平 + 重力对齐竖直"？**
   - ScanNet 是**手持 RGBD 拍摄**，相机 roll/pitch/yaw 每帧都变。
   - 若盒子按**相机系**对齐，XY 平面会随相机倾斜 → **斜插地面或斜插空中**（不可接受）。
   - 因此作者：**水平锚相机**（保证覆盖相机前方），**竖直锚地板**（`z=-0.05` 强制）→ 盒子永远"立在地板上"，Z 沿重力反方向。

2. **为什么"世界(重力)朝向"而不是"相机朝向"？**
   - GT 来自完整重建 CompleteScanNet（本身是世界/重力对齐）。
   - 盒子保持重力对齐，KDTree 赋标签跨帧一致、可视化自然。

3. **3.4m 是什么？**
   - 相机系盒子的 z 中心（z∈[0,6.8] → 中心 3.4）。
   - 恒定规则：盒子**水平中心** = 相机光轴前 3.4m 点的 XY。
   - 注意：**不是 3D 距离**（Z 贴地后 3D 距离随相机高度变）。

4. **"ego-like"本质**：
   - ScanNet 无 ego 定义，但作者的盒子 = "**机器人/相机前方、贴地、Z 向上** 的 3D box" —— 正是自动驾驶/机器人常用的 ego 系盒子语义。
   - 作者用"ScanNet 轴对齐世界 + 强制 z=地板"隐式实现了它；机器人场景可用固定 cam→ego 外参显式实现同样效果。

5. **代价**：世界对齐盒子 vs 相机视锥，重叠仅 ~31%（相机对齐可到 ~64.5%）—— 这是"地面对齐盒子"的固有代价，不是 bug。
