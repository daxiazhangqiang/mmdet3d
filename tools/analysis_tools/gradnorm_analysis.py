import re
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# ============================================================
# 配置
# ============================================================


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='分析训练日志中各 head 的梯度范数变化')
    parser.add_argument('log', help='训练日志文件路径')
    parser.add_argument('--out-dir', default=None, help='输出目录 (默认与日志同目录)')
    parser.add_argument('--start-epoch', type=int, default=3,
                        help='统计和可视化的起始 epoch (默认 3, 跳过前几个 epoch 的 warmup 噪声)')
    parser.add_argument('--head-names', default='Head_0,Head_1,Head_2',
                        help='逗号分隔的 head 名称，按 head 索引一一对应 (默认通用名，'
                             '可按任务覆盖，如 "RGBSeg,BEVOCC")')
    args = parser.parse_args()

    # head 名称（通用）：不写死具体任务名，可按 head 索引覆盖
    _names = [s.strip() for s in args.head_names.split(',')]
    head_names = {i: n for i, n in enumerate(_names)}

    log_file = args.log
    out_dir = args.out_dir or os.path.dirname(log_file) or '.'
    start_epoch = args.start_epoch

    # ============================================================
    # 解析日志
    # ============================================================
    pattern_line = re.compile(
        r'Epoch\(train\)\s+\[(\d+)\]\[(\d+)/\d+\].*?'
        r'grad_norm:\s*([\d.e+\-]+)\s+.*?'
        r'grad_norm_current:\s*([\d.e+\-]+)'
    )

    # 提取所有 head_N 的 loss 值 (排除 unused)
    pattern_head_loss = re.compile(r'loss_\S+_head_(\d+):\s*([\d.e+\-]+)')

    # 存储: (epoch, iter_in_epoch, grad_norm, grad_norm_current, head_losses_dict)
    records = []
    prev_head_losses = None  # 上一个iter的各head loss快照

    with open(log_file, 'r') as f:
        for line in f:
            m = pattern_line.search(line)
            if not m:
                continue

            epoch = int(m.group(1))
            iteration = int(m.group(2))
            grad_norm = float(m.group(3))
            grad_norm_current = float(m.group(4))

            # 提取当前行各 head 的 loss（排除 unused）
            head_losses = defaultdict(float)
            for hm in pattern_head_loss.finditer(line):
                if 'unused' in hm.group(0):
                    continue
                head_idx = int(hm.group(1))
                head_losses[head_idx] += float(hm.group(2))  # 同head多个loss累加作为指纹

            # 判断哪个 head 在当前 iter 被更新了。
            # 注意：日志的 loss 是窗口均值（log_processor window_size=50），
            # 每个 line 两个 head 的 loss 都会出现且都在缓慢变化，
            # 因此选"绝对变化最大"的 head 作为激活 head，比"第一个变化"更可靠。
            active_head = None
            if prev_head_losses is not None:
                best_hi, best_delta = None, 1e-8
                for hi, curr_val in head_losses.items():
                    prev_val = prev_head_losses.get(hi)
                    if prev_val is None:
                        continue
                    delta = abs(curr_val - prev_val)
                    if delta > best_delta:
                        best_delta, best_hi = delta, hi
                active_head = best_hi

            prev_head_losses = dict(head_losses)

            records.append({
                'epoch': epoch,
                'iter': iteration,
                'grad_norm': grad_norm,
                'grad_norm_current': grad_norm_current,
                'active_head': active_head,
            })

    print(f'解析完成，共 {len(records)} 条记录')

    # ============================================================
    # 按 epoch 聚合每个 head 的 grad_norm_current 和 ratio
    # ============================================================
    # head_data[head_idx]['epochs'], head_data[head_idx]['norms'], head_data[head_idx]['ratios']
    head_data = defaultdict(lambda: {'epochs': [], 'norms': [], 'ratios': []})

    # 按 epoch 分组
    epoch_groups = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r['active_head'] is not None:
            hi = r['active_head']
            epoch_groups[r['epoch']][hi].append({
                'norm': r['grad_norm_current'],
                'ratio': r['grad_norm_current'] / (r['grad_norm'] + 1e-12),
            })

    # 聚合: 取每个epoch每个head的均值
    for epoch in sorted(epoch_groups.keys()):
        for hi in sorted(epoch_groups[epoch].keys()):
            items = epoch_groups[epoch][hi]
            avg_norm = np.mean([x['norm'] for x in items])
            avg_ratio = np.mean([x['ratio'] for x in items])
            head_data[hi]['epochs'].append(epoch)
            head_data[hi]['norms'].append(avg_norm)
            head_data[hi]['ratios'].append(avg_ratio)

    colors = {0: '#e74c3c', 1: '#2ecc71', 2: '#3498db'}

    # ============================================================
    # 过滤: 仅保留 >= start_epoch 的数据
    # ============================================================
    if not epoch_groups:
        print('[WARN] 日志中无有效训练记录，无法分析')
        import sys; sys.exit(0)

    max_epoch = max(epoch_groups.keys())
    if max_epoch < start_epoch:
        print(f'[WARN] 总 epoch 数 ({max_epoch}) < start_epoch ({start_epoch}), '
              f'跳过绘图和均值统计，仅输出最后一个 epoch 的信息')
    else:
        epoch_groups = {e: v for e, v in epoch_groups.items() if e >= start_epoch}
        for hi in head_data:
            d = head_data[hi]
            filtered = [(e, n, r) for e, n, r in zip(d['epochs'], d['norms'], d['ratios']) if e >= start_epoch]
            if filtered:
                d['epochs'], d['norms'], d['ratios'] = zip(*filtered)
                d['epochs'] = list(d['epochs'])
                d['norms'] = list(d['norms'])
                d['ratios'] = list(d['ratios'])
            else:
                d['epochs'], d['norms'], d['ratios'] = [], [], []

        # ============================================================
        # 可视化
        # ============================================================

        # --- 图1: grad_norm_current ---
        fig1, ax1 = plt.subplots(figsize=(14, 6))
        for hi in sorted(head_data.keys()):
            d = head_data[hi]
            ax1.plot(d['epochs'], d['norms'], color=colors[hi], linewidth=2.0,
                    label=head_names.get(hi, f'Head_{hi}'), alpha=0.85)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('grad_norm_current')
        ax1.set_title(f'Gradient Norm per Head (epoch {start_epoch}+)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        fig1.tight_layout()
        fig1.savefig(os.path.join(out_dir, 'grad_norm_current.png'), dpi=150)
        print(f'图1已保存: {os.path.join(out_dir, "grad_norm_current.png")}')

        # --- 图2: grad_norm_current / grad_norm ---
        fig2, ax2 = plt.subplots(figsize=(14, 6))
        for hi in sorted(head_data.keys()):
            d = head_data[hi]
            ax2.plot(d['epochs'], d['ratios'], color=colors[hi], linewidth=2.0,
                    label=head_names.get(hi, f'Head_{hi}'), alpha=0.85)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('grad_norm_current / grad_norm')
        ax2.set_title(f'Gradient Ratio (epoch {start_epoch}+)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig2.tight_layout()
        fig2.savefig(os.path.join(out_dir, 'grad_norm_ratio.png'), dpi=150)
        print(f'图2已保存: {os.path.join(out_dir, "grad_norm_ratio.png")}')

        # ============================================================
        # 统计摘要
        # ============================================================
        print(f'\n=== 各 Head 梯度统计 (epoch {start_epoch}~{max_epoch} 均值) ===')
        print(f'{"Head":<20} {"grad_norm_current":>20} {"ratio":>10} {"活跃次数":>10}')
        for hi in sorted(head_data.keys()):
            norms = head_data[hi]['norms']
            ratios = head_data[hi]['ratios']
            count = sum(len(epoch_groups[e][hi]) for e in epoch_groups)
            print(f'{head_names.get(hi, f"Head_{hi}"):<20} {np.mean(norms):>20.2f} {np.mean(ratios):>10.4f} {count:>10}')

    # 最后一个 epoch 的统计
    last_epoch = max(epoch_groups.keys())
    print(f'\n=== 最后一个 Epoch ({last_epoch}) 各 Head 梯度统计 ===')
    print(f'{"Head":<20} {"grad_norm_current":>20} {"ratio":>10} {"iter数":>10}')
    for hi in sorted(head_data.keys()):
        if last_epoch in epoch_groups and hi in epoch_groups[last_epoch]:
            items = epoch_groups[last_epoch][hi]
            avg_n = np.mean([x['norm'] for x in items])
            avg_r = np.mean([x['ratio'] for x in items])
            print(f'{head_names.get(hi, f"Head_{hi}"):<20} {avg_n:>20.2f} {avg_r:>10.4f} {len(items):>10}')
        else:
            print(f'{head_names.get(hi, f"Head_{hi}"):<20} {"N/A":>20} {"N/A":>10} {0:>10}')

    if max_epoch >= start_epoch:
        plt.show()

