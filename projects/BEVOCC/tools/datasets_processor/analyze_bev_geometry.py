# 空间诊断：白/灰/语义 BEV 格相对相机的分布（确认矩形环的来源）
import pickle, glob, numpy as np, random, sys
sys.path.insert(0, '/home/zhangqiang/mmdetection3d')
from projects.BEVOCC.tools.datasets_processor.prepare_occscannet_bev import bev_from_target

VX = 0.08; NY = NX = 60; NZ = 36
pkls = glob.glob('gathered_data/*/*.pkl')
rng = random.Random(2)
chosen = rng.sample(pkls, 8)

tot = {'sem': [], 'white': [], 'gray': []}
for p in chosen:
    d = pickle.load(open(p, 'rb'))
    t = np.asarray(d['target_1_4']).reshape(NY, NX, NZ)
    bev, _ = bev_from_target(t, 1.5)
    vo = np.asarray(d['voxel_origin'])
    cp = np.asarray(d['cam_pose'])
    cam = cp[:3, 3]
    fwd = cp[:3, 2]
    right = cp[:3, 0]
    gy, gx = np.meshgrid(np.arange(NY) * VX + VX / 2, np.arange(NX) * VX + VX / 2,
                         indexing='ij')  # (60,60)
    rel = np.stack([vo[0] + gx - cam[0], vo[1] + gy - cam[1]], -1)  # (60,60,2)
    fd = rel @ fwd[:2]
    lt = rel @ right[:2]
    for name, sel in [('sem', (bev >= 1) & (bev <= 11)),
                      ('white', bev == 0), ('gray', bev == 255)]:
        if sel.any():
            tot[name].append((fd[sel].mean(), lt[sel].mean(),
                              np.abs(lt[sel]).mean(), int(sel.sum()),
                              fd[sel].min(), fd[sel].max()))

print(f'{"类别":6s} {"前向均":>7s} {"侧向均":>7s} {"|侧向|均":>8s} '
      f'{"格数":>7s} {"前向[min,max]":>16s}')
for name, rows in tot.items():
    fd = np.mean([r[0] for r in rows])
    lt = np.mean([r[1] for r in rows])
    alt = np.mean([r[2] for r in rows])
    n = sum(r[3] for r in rows)
    fmin = min(r[4] for r in rows)
    fmax = max(r[5] for r in rows)
    print(f'{name:6s} {fd:7.1f} {lt:7.1f} {alt:8.1f} {n:7d} '
          f'[{fmin:5.1f},{fmax:5.1f}]')
print()
print('相机高~1.45m; 网格前向1.0~5.8m, 侧向±2.4m; 水平半FOV~29°, 垂直半FOV~22.5°')
print('地面在距相机 ~1.45/tan(22.5°)≈3.5m 以内位于图像底边之下(相机看不到)')
