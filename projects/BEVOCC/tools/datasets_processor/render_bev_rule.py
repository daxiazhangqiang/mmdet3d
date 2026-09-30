# 渲染一帧的 BEV 规则归因图：白=强制空/视锥自由空, 灰=重建缺口/包围盒外, 语义
import pickle, numpy as np, cv2, sys, glob
sys.path.insert(0, '/home/zhangqiang/mmdetection3d')
from projects.BEVOCC.tools.datasets_processor.prepare_occscannet_bev import bev_from_target
from projects.BEVOCC.tools.datasets_processor.visualize_occscannet_gt import ISO12_RGB, COLOR_UNKNOWN_RGB

VX = 0.08; Z0 = -0.05; NY = NX = 60; NZ = 36
ROOT = '/home/zhangqiang/datasets/OccScanNet'
pkl = sorted(glob.glob(ROOT + '/gathered_data/*/*.pkl'))[0]
d = pickle.load(open(pkl, 'rb'))
t = np.asarray(d['target_1_4']).reshape(NY, NX, NZ).astype(np.int64)
vo = np.asarray(d['voxel_origin'], np.float64)
cp = np.asarray(d['cam_pose'], np.float64)
K = np.asarray(d['intrinsic'], np.float64)[:3, :3]
inv = np.linalg.inv(cp)

# 视锥可投影
iy, ix, iz = np.indices((NY, NX, NZ))
w = np.stack([ix * VX, iy * VX, iz * VX], -1) + VX / 2.0 + vo
cam = (inv[:3, :3] @ w.reshape(-1, 3).T + inv[:3, 3:]).T
pix = (K @ cam.T).T; pix = pix / pix[:, -1:]
proj = ((pix[:, 0] >= 0) & (pix[:, 0] < 1296) & (pix[:, 1] >= 0) &
        (pix[:, 1] < 968) & (cam[:, 2] > 0)).reshape(NY, NX, NZ)
zok = (Z0 + np.arange(NZ) * VX) < 1.5
tz, prz = t[:, :, zok], proj[:, :, zok]

sem = (tz >= 1) & (tz <= 11)
emp = tz == 0
unk = tz == 255

bev, _ = bev_from_target(t, 1.5)
frustum_foot = prz.any(2)                 # 视锥足迹
coverage = (tz != 255).any(2)             # 重建覆盖（该列有非255数据）

# 规则归因（每列）
n_forced = (emp & ~prz).sum(2)
n_fr_free = (emp & prz).sum(2)
n_gap = unk.sum(2)

rule = np.full((NY, NX), 0, np.uint8)     # 0=语义, 1=强制空, 2=视锥自由空, 3=重建缺口
rule[bev == 0] = np.where(n_forced[bev == 0] > 0, 1, 2)
rule[bev == 255] = 3

# 上色
def color_rule(r):
    out = np.zeros((*r.shape, 3), np.uint8)
    out[r == 0] = ISO12_RGB[1]            # 语义用红色占位(此处不细分类)
    out[r == 1] = (255, 255, 255)         # 强制空 白
    out[r == 2] = (200, 200, 200)         # 视锥自由空 浅灰
    out[r == 3] = (90, 90, 90)            # 重建缺口 深灰
    return out

# 轮廓线: 视锥足迹=红, 重建覆盖=蓝
bev_color = np.zeros((*bev.shape, 3), np.uint8)
semc = (bev >= 1) & (bev <= 11)
bev_color[semc] = ISO12_RGB[bev[semc]][:, ::-1]
bev_color[bev == 0] = (255, 255, 255)
bev_color[bev == 255] = COLOR_UNKNOWN_RGB[::-1]
ov = bev_color.copy()
for y, x in zip(*np.where(frustum_foot)):
    ov[y, x] = (0, 0, 255)
for y, x in zip(*np.where(coverage & ~frustum_foot)):
    ov[y, x] = (255, 0, 0)

r = 3
h, wd = 60, 60
big = np.zeros((h * r, wd * r * 3, 3), np.uint8)
for k, img in enumerate([bev_color, color_rule(rule), ov]):
    big[:, k * wd * r:(k + 1) * wd * r] = cv2.resize(img, (wd * r, h * r),
                                                     interpolation=cv2.INTER_NEAREST)
tag = pkl.split('/')[-2] + '_' + pkl.split('/')[-1][:-4]
outp = '/home/zhangqiang/mmdetection3d/work_dirs/bev_rule_%s.png' % tag
cv2.imwrite(outp, big)
print('saved', outp)
print('左=BEV标签  中=规则归因(白=强制空/浅灰=视锥自由空/深灰=重建缺口/红=语义)')
print('右=BEV标签+轮廓(红框=视锥足迹, 蓝=重建覆盖但无视锥投影)')
print('格数: 语义=%d 强制空=%d 视锥自由空=%d 重建缺口=%d' % (
    (rule == 0).sum(), (rule == 1).sum(), (rule == 2).sum(), (rule == 3).sum()))
