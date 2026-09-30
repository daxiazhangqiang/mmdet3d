"""根据 data/sunrgbd/meta_info.json 绘制 SUN RGB-D 37 类语义分割图例 PNG。

图例内容：class_id — class_name — palette 颜色块，两列排布，保存到
data/sunrgbd/sunrgbd_seg_legend.png。

用法::

    python projects/BEVOCC/tools/draw_sunrgbd_legend.py
"""

import argparse
import json
import os

from PIL import Image, ImageDraw, ImageFont

# 常见 Linux 字体，找不到则用 PIL 默认字体
_FONT_CANDIDATES = [
    '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/TTF/DejaVuSans.ttf',
]


def load_font(size):
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:  # noqa: BLE001
                continue
    return ImageFont.load_default()


def _text_width(text, font):
    """精确计算文本像素宽度（Pillow>=8 用 getlength，否则用 getbbox）。"""
    if hasattr(font, 'getlength'):
        return font.getlength(text)
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0]


def draw_legend(meta, out_path):
    names = meta['class_name']
    ids = meta['class_id']
    palette = [tuple(c) for c in meta['palette']]
    assert len(names) == len(ids) == len(palette), 'meta_info 字段长度不一致'

    # 在 1~37 类前追加 0 号：未标注（黑色，不参与训练）
    names = ['unlabeled'] + names
    ids = [0] + ids
    palette = [(0, 0, 0)] + palette

    n = len(names)
    n_cols = 2
    n_rows = (n + n_cols - 1) // n_cols

    swatch_w, swatch_h = 76, 30
    row_h = 46
    col_pad = 20
    text_gap = 12
    gap = 48
    font = load_font(20)
    title_font = load_font(32)
    sub_font = load_font(17)

    # 按文字实际宽度排布，避免文字被截断
    texts = [f'{cid:02d}  {name}' for cid, name in zip(ids, names)]
    max_text_w = max(_text_width(t, font) for t in texts)
    col_w = col_pad + swatch_w + text_gap + max_text_w + col_pad

    title_text = 'SUN RGB-D 37-class Semantic Segmentation Legend'
    subtitle = 'class_id -- class_name -- palette color'
    title_w = _text_width(title_text, title_font)
    sub_w = _text_width(subtitle, sub_font)
    img_w = max(n_cols * col_w + (n_cols - 1) * gap + 2 * col_pad,
                title_w + 2 * col_pad, sub_w + 2 * col_pad)

    # 顶部标题区：标题 + 副标题各自占位 + 间距，避免与图例重叠
    title_top = 16
    title_h_act = 40
    sub_top = title_top + title_h_act + 8
    sub_h_act = 24
    rows_top = sub_top + sub_h_act + 16
    img_h = rows_top + n_rows * row_h + 20

    img = Image.new('RGB', (int(img_w), int(img_h)), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((col_pad, title_top), title_text, fill=(20, 20, 20),
              font=title_font)
    draw.text((col_pad, sub_top), subtitle, fill=(90, 90, 90), font=sub_font)

    for idx, (cid, name, color) in enumerate(zip(ids, names, palette)):
        col = idx // n_rows
        row = idx % n_rows
        x = col_pad + col * (col_w + gap)
        y = rows_top + row * row_h + (row_h - swatch_h) // 2
        # 颜色块（垂直居中）
        draw.rectangle([x, y, x + swatch_w, y + swatch_h], fill=color,
                       outline=(0, 0, 0), width=1)
        # 文字: class_id + class_name
        draw.text((x + swatch_w + text_gap, y + 2), f'{cid:02d}  {name}',
                  fill=(20, 20, 20), font=font)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path)
    print(f'图例已保存: {out_path} ({img.size[0]}x{img.size[1]})')


def main():
    ap = argparse.ArgumentParser(description='绘制 SUN RGB-D 语义分割图例')
    ap.add_argument('--meta', default='data/sunrgbd/meta_info.json')
    ap.add_argument('--out', default='data/sunrgbd/sunrgbd_seg_legend.png')
    args = ap.parse_args()
    with open(args.meta) as f:
        meta = json.load(f)
    draw_legend(meta, args.out)


if __name__ == '__main__':
    main()
