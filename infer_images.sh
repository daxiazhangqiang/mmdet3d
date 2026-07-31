 #!/bin/bash
set -euo pipefail

# ============================================================
# 多任务推理脚本 — 支持 bbox / pose / face 三种 head
# ============================================================
# 用法:
#   bash infer_images.sh <img_dir> <config> <weight> [options]
#
# 示例:
#   bash infer_images.sh zhangqiang/free_test/ \
#       work_dirs/xxx/xxx.py \
#       work_dirs/xxx/epoch_96.pth \
#       --head_idx 0 --out_dir zhangqiang/free_test_bbox
# ============================================================

usage() {
    cat <<EOF
Usage: $0 <img_dir> <config> <weight> [--out_dir DIR] [--head_idx N] [--device DEV] [--score_thr THR]

  img_dir      输入图片目录
  config       模型配置文件 (.py)
  weight       模型权重文件 (.pth)

Options:
  --out_dir DIR     输出目录 (默认: \${img_dir}_out_head\${head_idx})
  --head_idx N      推理的 head 索引: 0=bbox, 1=pose, 2=face (默认: 0)
  --device DEV      推理设备 (默认: cuda:0)
  --score_thr THR   分数阈值 (默认: 0.3)
  -h, --help        显示帮助
EOF
    exit 0
}

# --- 解析参数 ---
HEAD_IDX=0
DEVICE="cuda:0"
SCORE_THR=0.3
OUT_DIR=""

# 前三个为位置参数
if [ $# -lt 3 ]; then
    usage
fi

IMG_DIR="$1"
CONFIG="$2"
WEIGHT="$3"
shift 3

while [ $# -gt 0 ]; do
    case "$1" in
        --out_dir)   OUT_DIR="$2"; shift 2 ;;
        --head_idx)  HEAD_IDX="$2"; shift 2 ;;
        --device)    DEVICE="$2"; shift 2 ;;
        --score_thr) SCORE_THR="$2"; shift 2 ;;
        -h|--help)   usage ;;
        *)           echo "未知参数: $1"; usage ;;
    esac
done

# --- 输入校验 ---
if [ ! -d "$IMG_DIR" ]; then
    echo "错误: 图片目录不存在: $IMG_DIR"
    exit 1
fi

if [ ! -f "$CONFIG" ]; then
    echo "错误: 配置文件不存在: $CONFIG"
    exit 1
fi

if [ ! -f "$WEIGHT" ]; then
    echo "错误: 权重文件不存在: $WEIGHT"
    exit 1
fi

# --- 默认输出目录 ---
if [ -z "$OUT_DIR" ]; then
    OUT_DIR="${IMG_DIR%/}_out_head${HEAD_IDX}"
fi
mkdir -p "$OUT_DIR"

# --- 执行推理 ---
echo "=========================================="
echo " 图片目录 : $IMG_DIR"
echo " 配置文件 : $CONFIG"
echo " 权重文件 : $WEIGHT"
echo " 输出目录 : $OUT_DIR"
echo " Head索引 : $HEAD_IDX"
echo " 设备     : $DEVICE"
echo " 分数阈值 : $SCORE_THR"
echo "=========================================="

python tools/inference.py "$IMG_DIR" "$CONFIG" \
    --weights "$WEIGHT" \
    --out-dir "$OUT_DIR" \
    --head_idx "$HEAD_IDX" \
    --device "$DEVICE" \
    --pred-score-thr "$SCORE_THR"