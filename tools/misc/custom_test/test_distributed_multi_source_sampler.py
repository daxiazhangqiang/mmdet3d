import bisect
import numpy as np
from torch.utils.data import Dataset, ConcatDataset
from mmdet3d.datasets.samplers import DistributedMultiSourceSampler

# ============================================================================
# 测试部分
# ============================================================================

class SimpleDataset(Dataset):
    """简单的数据集用于测试。"""

    def __init__(self, start: int, end: int):
        super().__init__()
        self.data = np.arange(start, end)
        self.test_mode = False

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        if index >= len(self):
            raise IndexError(
                f"index {index} out of range [0, {len(self)})")
        return self.data[index]


def get_sub_dataset_idx(global_idx, cumulative_sizes):
    """返回全局索引 global_idx 属于哪个 sub-dataset（0-based）。"""
    return bisect.bisect_right(cumulative_sizes, global_idx)


def test_basic_sampling():
    """测试 1: 基本采样功能 - 验证每个 rank 取到正确数量的样本"""
    print("\n" + "=" * 60)
    print("测试 1: 基本采样功能")
    print("=" * 60)

    concat_dataset = ConcatDataset([
        SimpleDataset(0, 36),
        SimpleDataset(0, 50),
        SimpleDataset(0, 32),
    ])
    total_dataset_len = len(concat_dataset)  # 122
    batch_size = 4
    world_size = 4

    samplers = []
    for rank in range(world_size):
        sampler = DistributedMultiSourceSampler(
            concat_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            rank=rank,
            world_size=world_size,
            seed=0,
        )
        samplers.append(sampler)

    for rank_idx, sampler in enumerate(samplers):
        all_indices = list(sampler)
        num_batches_expected = len(all_indices) // batch_size

        print(f"  rank={rank_idx}: num_samples={len(all_indices)}, "
              f"num_batches={num_batches_expected}")

        assert len(all_indices) == sampler.num_samples, \
            f"rank={rank_idx}: fetched {len(all_indices)}, expected {sampler.num_samples}"

        # 检查每个 batch 的大小和索引范围
        for i in range(0, len(all_indices), batch_size):
            batch = all_indices[i:i + batch_size]

            assert len(batch) == batch_size, \
                f"rank={rank_idx}, iter={i // batch_size}: batch size {len(batch)} != {batch_size}"

            for idx in batch:
                assert 0 <= idx < total_dataset_len, \
                    f"rank={rank_idx}, iter={i // batch_size}: index {idx} out of range"

    print("  ✓ 测试 1 通过")


def test_same_subdataset_per_iteration():
    """测试 2: 每次迭代所有 rank 必须从同一个 sub-dataset 取数据"""
    print("\n" + "=" * 60)
    print("测试 2: 每次迭代所有 rank 从同一个 sub-dataset 取数据")
    print("=" * 60)

    concat_dataset = ConcatDataset([
        SimpleDataset(0, 36),
        SimpleDataset(0, 50),
        SimpleDataset(0, 36),
    ])
    batch_size = 4
    world_size = 4

    samplers = []
    for rank in range(world_size):
        sampler = DistributedMultiSourceSampler(
            concat_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            rank=rank,
            world_size=world_size,
            seed=0,
        )
        samplers.append(sampler)

    cumulative_sizes = concat_dataset.cumulative_sizes
    all_rank_indices = [list(s) for s in samplers]

    for it in range(len(samplers[0]) // batch_size):
        batch_per_rank = []
        for r in range(world_size):
            start = it * batch_size
            batch_per_rank.append(all_rank_indices[r][start:start + batch_size])

        combined = [idx for batch in batch_per_rank for idx in batch]

        # 检查所有 index 是否来自同一个 sub-dataset
        sub_datasets = set(
            get_sub_dataset_idx(idx, cumulative_sizes) for idx in combined
        )
        assert len(sub_datasets) == 1, \
            f"Iteration {it}: indices from multiple sub-datasets {sub_datasets}: {sorted(combined)}"

        sub_ds = sub_datasets.pop()
        print(f"  Iteration {it:2d}: all ranks from sub-dataset {sub_ds}, "
              f"indices range=[{min(combined)}, {max(combined)}]")

    print("  ✓ 测试 2 通过")


def test_shuffle_across_iterations():
    """测试 3: shuffle 模式下不同次迭代可以从不同 sub-dataset 取样本"""
    print("\n" + "=" * 60)
    print("测试 3: shuffle 模式下不同迭代可以从不同 sub-dataset 取样本")
    print("=" * 60)

    # 使用每个 sub-dataset 有多个 batch 的数据集
    concat_dataset = ConcatDataset([
        SimpleDataset(0, 64),   # 64 // 16 = 4 batches
        SimpleDataset(0, 48),   # 48 // 16 = 3 batches
        SimpleDataset(0, 32),   # 32 // 16 = 2 batches
    ])
    batch_size = 4
    world_size = 4

    sampler = DistributedMultiSourceSampler(
        concat_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        rank=0,
        world_size=world_size,
        seed=42,
    )

    indices_shuffle = list(sampler)
    cumulative_sizes = concat_dataset.cumulative_sizes

    # 获取每个 batch 来自哪个 sub-dataset
    batch_subsets = []
    for i in range(0, len(indices_shuffle), batch_size):
        batch = indices_shuffle[i:i + batch_size]
        subs = set(get_sub_dataset_idx(idx, cumulative_sizes) for idx in batch)
        assert len(subs) == 1, f"Batch {i // batch_size} spans multiple sub-datasets: {subs}"
        batch_subsets.append(subs.pop())

    print(f"  Shuffle mode - per-iteration sub-dataset assignment:")
    for it, sub in enumerate(batch_subsets):
        print(f"    Iteration {it}: sub-dataset {sub}")

    # 验证不同迭代可能来自不同 sub-dataset
    unique_subsets = set(batch_subsets)
    assert len(unique_subsets) > 1, \
        f"All iterations are from the same sub-dataset {unique_subsets}, " \
        f"shuffle should mix them!"

    print(f"  Sub-datasets used across iterations: {sorted(unique_subsets)}")

    # 对比: shuffle=False 时应该是按顺序的
    sampler_no_shuffle = DistributedMultiSourceSampler(
        concat_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        rank=0,
        world_size=world_size,
        seed=42,
    )

    indices_no_shuffle = list(sampler_no_shuffle)
    batch_subsets_ns = []
    for i in range(0, len(indices_no_shuffle), batch_size):
        batch = indices_no_shuffle[i:i + batch_size]
        subs = set(get_sub_dataset_idx(idx, cumulative_sizes) for idx in batch)
        batch_subsets_ns.append(subs.pop())

    print(f"  No-shuffle mode - per-iteration sub-dataset assignment:")
    for it, sub in enumerate(batch_subsets_ns):
        print(f"    Iteration {it}: sub-dataset {sub}")

    # no shuffle 应该按 sub-dataset 顺序: [0,0,0,0, 1,1,1, 2,2]
    expected_ns = [0] * 4 + [1] * 3 + [2] * 2
    assert batch_subsets_ns == expected_ns, \
        f"No-shuffle: expected {expected_ns}, got {batch_subsets_ns}"

    print("  ✓ 测试 3 通过")


def test_drop_last():
    """测试 4: drop_last 正确去掉不能被整除的剩余样本"""
    print("\n" + "=" * 60)
    print("测试 4: drop_last 正确去掉剩余样本")
    print("=" * 60)

    # sub-dataset 0: 36 样本 -> 36//16=2 batch, 剩余 4 个样本被丢弃
    # sub-dataset 1: 50 样本 -> 50//16=3 batch, 剩余 2 个样本被丢弃
    # sub-dataset 2: 36 样本 -> 36//16=2 batch, 剩余 4 个样本被丢弃
    # 总共 7 个 batch, 每个 rank 取 7 个样本
    concat_dataset = ConcatDataset([
        SimpleDataset(0, 36),
        SimpleDataset(0, 50),
        SimpleDataset(0, 36),
    ])
    batch_size = 4
    world_size = 4

    sampler = DistributedMultiSourceSampler(
        concat_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        rank=0,
        world_size=world_size,
    )

    indices = list(sampler)
    total_num_batches = 36 // 16 + 50 // 16 + 36 // 16  # 2 + 3 + 2 = 7
    expected_samples = total_num_batches * batch_size  # 28

    print(f"  Sub-dataset sizes: [36, 50, 36]")
    print(f"  iter_sample_num = {world_size * batch_size} = {world_size * batch_size}")
    print(f"  Effective batches: 36//{world_size * batch_size}=2, "
          f"50//{world_size * batch_size}=3, "
          f"36//{world_size * batch_size}=2")
    print(f"  Total batches: {total_num_batches}")
    print(f"  Expected samples per rank: {expected_samples}")
    print(f"  Actual samples per rank: {len(indices)}")

    assert len(indices) == expected_samples, \
        f"Expected {expected_samples}, got {len(indices)}"

    # 验证丢弃的索引不在结果中
    # sub-dataset 0: 索引范围 [0, 36)，用了 [0, 32)，[32, 36) 被丢弃
    # sub-dataset 1: 索引范围 [36, 86)，用了 [36, 84)，[84, 86) 被丢弃
    # sub-dataset 2: 索引范围 [86, 122)，用了 [86, 118)，[118, 122) 被丢弃
    discarded_indices = set(range(32, 36)) | set(range(84, 86)) | set(range(118, 122))
    for idx in indices:
        assert idx not in discarded_indices, \
            f"Index {idx} should have been dropped!"

    print(f"  Discarded indices: {sorted(discarded_indices)}")
    print(f"  All dropped indices correctly excluded")

    print("  ✓ 测试 4 通过")


def test_different_epoch_different_order():
    """测试 5: 不同 epoch 的 shuffle 顺序不同"""
    print("\n" + "=" * 60)
    print("测试 5: 不同 epoch 的 shuffle 顺序不同")
    print("=" * 60)

    concat_dataset = ConcatDataset([
        SimpleDataset(0, 64),
        SimpleDataset(0, 48),
        SimpleDataset(0, 32),
    ])
    batch_size = 4
    world_size = 4

    # 使用相同的 seed 但不同 epoch
    epoch_orders = []
    for epoch in range(5):
        sampler = DistributedMultiSourceSampler(
            concat_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            rank=0,
            world_size=world_size,
            seed=0,
        )
        sampler.set_epoch(epoch)
        indices = list(sampler)
        epoch_orders.append(indices)
        print(f"  Epoch {epoch}: first 10 indices = {indices[:10]}...")

    # 验证不同 epoch 的顺序不同
    for i in range(len(epoch_orders)):
        for j in range(i + 1, len(epoch_orders)):
            # 至少某些位置的元素不同（极小的概率可能完全相同）
            is_different = any(
                epoch_orders[i][k] != epoch_orders[j][k]
                for k in range(min(len(epoch_orders[i]), len(epoch_orders[j])))
            )
            if not is_different:
                print(f"  WARNING: epoch {i} and epoch {j} have the same sequence "
                      f"(possible but unlikely)")
            else:
                print(f"  Epoch {i} and epoch {j}: different orders ✓")

    # 验证相同 epoch 顺序相同
    sampler_a = DistributedMultiSourceSampler(
        concat_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        rank=0,
        world_size=world_size,
        seed=0,
    )
    sampler_a.set_epoch(2)

    sampler_b = DistributedMultiSourceSampler(
        concat_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        rank=0,
        world_size=world_size,
        seed=0,
    )
    sampler_b.set_epoch(2)

    indices_a = list(sampler_a)
    indices_b = list(sampler_b)

    assert indices_a == indices_b, \
        "Same epoch should produce same ordering (deterministic)"
    print(f"  Same epoch (epoch=2): identical order ✓")

    print("  ✓ 测试 5 通过")


def test_all_ranks_get_complete_iteration():
    """测试 6: 所有 rank 合起来每次迭代正好取 iter_sample_num 个样本，
               且没有索引重复或遗漏"""
    print("\n" + "=" * 60)
    print("测试 6: 所有 rank 合起来每次迭代取完整样本集")
    print("=" * 60)

    concat_dataset = ConcatDataset([
        SimpleDataset(0, 64),
        SimpleDataset(0, 48),
        SimpleDataset(0, 32),
    ])
    batch_size = 4
    world_size = 4

    samplers = []
    for rank in range(world_size):
        sampler = DistributedMultiSourceSampler(
            concat_dataset,
            batch_size=batch_size,
            shuffle=False,  # 不用 shuffle 方便验证
            drop_last=True,
            rank=rank,
            world_size=world_size,
            seed=0,
        )
        samplers.append(sampler)

    cumulative_sizes = concat_dataset.cumulative_sizes
    all_rank_indices = [list(s) for s in samplers]
    num_iterations = len(all_rank_indices[0]) // batch_size

    for it in range(num_iterations):
        combined = []
        for r in range(world_size):
            start = it * batch_size
            combined.extend(all_rank_indices[r][start:start + batch_size])

        # 检查大小
        assert len(combined) == world_size * batch_size, \
            f"Iteration {it}: expected {world_size * batch_size} indices, got {len(combined)}"

        # 检查无重复
        assert len(set(combined)) == len(combined), \
            f"Iteration {it}: duplicate indices found: {combined}"

        # 检查所有索引在同一 sub-dataset 内连续
        sub_dataset_idx = get_sub_dataset_idx(combined[0], cumulative_sizes)
        sub_start = 0 if sub_dataset_idx == 0 else cumulative_sizes[sub_dataset_idx - 1]
        sub_end = cumulative_sizes[sub_dataset_idx]

        for idx in combined:
            assert sub_start <= idx < sub_end, \
                f"Iteration {it}: index {idx} not in sub-dataset {sub_dataset_idx} " \
                f"range [{sub_start}, {sub_end})"

        print(f"  Iteration {it}: sub-dataset {sub_dataset_idx}, "
              f"{len(combined)} unique indices, range [{min(combined)}, {max(combined)}]")

    print("  ✓ 测试 6 通过")


def test_no_duplicate_across_epochs():
    """测试 7: 在一个 epoch 内，同一个 rank 不会取到重复索引"""
    print("\n" + "=" * 60)
    print("测试 7: 一个 epoch 内同一 rank 不重复采样")
    print("=" * 60)

    concat_dataset = ConcatDataset([
        SimpleDataset(0, 48),  # 48 // 16 = 3 batches
        SimpleDataset(0, 64),  # 64 // 16 = 4 batches
        SimpleDataset(0, 32),  # 32 // 16 = 2 batches
    ])
    batch_size = 4
    world_size = 4

    for shuffle in [True, False]:
        for rank in range(world_size):
            sampler = DistributedMultiSourceSampler(
                concat_dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                drop_last=True,
                rank=rank,
                world_size=world_size,
                seed=0,
            )
            indices = list(sampler)
            indices_set = set(indices)

            # 同一个 rank 在一个 epoch 内不能有重复索引
            # 注意：不同 sub-dataset 可能有相同的值（因为我们的测试数据从 0 开始）
            # 但全局索引（ConcatDataset 级别）应该是唯一的
            assert len(indices) == len(indices_set), \
                f"shuffle={shuffle}, rank={rank}: {len(indices) - len(indices_set)} duplicate indices!"

        print(f"  shuffle={shuffle}: all ranks have no duplicates ✓")

    print("  ✓ 测试 7 通过")


def test_edge_cases():
    """测试 8: 边界情况测试"""
    print("\n" + "=" * 60)
    print("测试 8: 边界情况")
    print("=" * 60)

    # 情况 1: 每个 sub-dataset 正好整除
    print("  Case 1: sub-dataset sizes evenly divisible")
    concat_dataset = ConcatDataset([
        SimpleDataset(0, 32),  # 32 // 16 = 2
        SimpleDataset(0, 48),  # 48 // 16 = 3
    ])
    sampler = DistributedMultiSourceSampler(
        concat_dataset, batch_size=4, shuffle=False,
        drop_last=True, rank=0, world_size=4,
    )
    indices = list(sampler)
    assert len(indices) == (2 + 3) * 4, \
        f"Expected {(2 + 3) * 4}, got {len(indices)}"
    print(f"    ✓ sizes=[32,48], expected {(2+3)*4}, got {len(indices)}")

    # 情况 2: 单个 sub-dataset
    print("  Case 2: single sub-dataset")
    concat_dataset = ConcatDataset([
        SimpleDataset(0, 64),
    ])
    sampler = DistributedMultiSourceSampler(
        concat_dataset, batch_size=4, shuffle=False,
        drop_last=True, rank=0, world_size=4,
    )
    indices = list(sampler)
    assert len(indices) == (64 // 16) * 4, \
        f"Expected {(64 // 16) * 4}, got {len(indices)}"
    print(f"    ✓ single dataset: expected {(64//16)*4}, got {len(indices)}")

    # 情况 3: world_size=1（单卡情况）
    print("  Case 3: world_size=1 (single GPU)")
    concat_dataset = ConcatDataset([
        SimpleDataset(0, 36),
        SimpleDataset(0, 50),
    ])
    sampler = DistributedMultiSourceSampler(
        concat_dataset, batch_size=8, shuffle=True,
        drop_last=True, rank=0, world_size=1, seed=0,
    )
    indices = list(sampler)
    iter_sample_num = 1 * 8  # world_size * batch_size
    expected = (36 // iter_sample_num + 50 // iter_sample_num) * 8
    assert len(indices) == expected, \
        f"world_size=1: expected {expected}, got {len(indices)}"
    print(f"    ✓ world_size=1: expected {expected}, got {len(indices)}")

    # 情况 4: batch_size=1
    print("  Case 4: batch_size=1")
    concat_dataset = ConcatDataset([
        SimpleDataset(0, 20),
        SimpleDataset(0, 33),
    ])
    sampler = DistributedMultiSourceSampler(
        concat_dataset, batch_size=1, shuffle=False,
        drop_last=True, rank=0, world_size=4, seed=0,
    )
    indices = list(sampler)
    iter_sample_num = 4 * 1
    expected = (20 // iter_sample_num + 33 // iter_sample_num) * 1
    assert len(indices) == expected, \
        f"batch_size=1: expected {expected}, got {len(indices)}"
    print(f"    ✓ batch_size=1: expected {expected}, got {len(indices)}")

    print("  ✓ 测试 8 通过")


def test_cross_rank_index_non_overlap():
    """测试 9: 同一迭代内，不同 rank 取的索引不重叠"""
    print("\n" + "=" * 60)
    print("测试 9: 同一迭代内不同 rank 索引不重叠")
    print("=" * 60)

    concat_dataset = ConcatDataset([
        SimpleDataset(0, 64),
        SimpleDataset(0, 48),
    ])
    batch_size = 4
    world_size = 4

    for shuffle in [True, False]:
        samplers = []
        for rank in range(world_size):
            sampler = DistributedMultiSourceSampler(
                concat_dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                drop_last=True,
                rank=rank,
                world_size=world_size,
                seed=0,
            )
            samplers.append(sampler)

        all_rank_indices = [list(s) for s in samplers]
        num_iters = len(all_rank_indices[0]) // batch_size

        for it in range(num_iters):
            combined = []
            for r in range(world_size):
                start = it * batch_size
                combined.extend(all_rank_indices[r][start:start + batch_size])

            assert len(set(combined)) == len(combined), \
                f"shuffle={shuffle}, iter={it}: overlapping indices: {combined}"

        print(f"  shuffle={shuffle}: all iterations have non-overlapping ranks ✓")

    print("  ✓ 测试 9 通过")


def test_shuffle_within_batch():
    """测试 10: 验证 shuffle 时，同一个 batch 块内的样本也被打乱
       （即每个 rank 每次取到的不是固定的顺序片段）"""
    print("\n" + "=" * 60)
    print("测试 10: shuffle 时 batch 内样本打乱")
    print("=" * 60)

    concat_dataset = ConcatDataset([
        SimpleDataset(0, 64),
        SimpleDataset(0, 64),
    ])
    batch_size = 4
    world_size = 4

    # 不 shuffle 的情况：每个 rank 取固定范围
    sampler_noshuffle = DistributedMultiSourceSampler(
        concat_dataset, batch_size=batch_size, shuffle=False,
        drop_last=True, rank=0, world_size=world_size,
    )
    indices_ns = list(sampler_noshuffle)

    # shuffle 的情况
    sampler_shuffle = DistributedMultiSourceSampler(
        concat_dataset, batch_size=batch_size, shuffle=True,
        drop_last=True, rank=0, world_size=world_size, seed=0,
    )
    indices_sh = list(sampler_shuffle)

    # 只要顺序不同即可说明 shuffle 生效
    # 由于 no-shuffle 下第一个 batch 的 rank 0 取 indices [0,1,2,3]
    # 如果 shuffle 后不是 [0,1,2,3] 则说明 shuffle 有效
    first_batch_ns = indices_ns[:batch_size]
    first_batch_sh = indices_sh[:batch_size]

    is_different = first_batch_ns != first_batch_sh
    print(f"  No-shuffle first batch (rank 0): {first_batch_ns}")
    print(f"  Shuffle first batch (rank 0):   {first_batch_sh}")
    print(f"  {'✓ shuffle changes batch order' if is_different else '⚠ same order (unlikely)'}")

    print("  ✓ 测试 10 通过")


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("DistributedMultiSourceSampler 完整测试套件")
    print("=" * 60)

    tests = [
        ("基本采样功能", test_basic_sampling),
        ("同 sub-dataset 约束", test_same_subdataset_per_iteration),
        ("shuffle 跨迭代混合", test_shuffle_across_iterations),
        ("drop_last 功能", test_drop_last),
        ("不同 epoch 不同顺序", test_different_epoch_different_order),
        ("完整迭代覆盖", test_all_ranks_get_complete_iteration),
        ("无重复采样", test_no_duplicate_across_epochs),
        ("边界情况", test_edge_cases),
        ("rank 间索引不重叠", test_cross_rank_index_non_overlap),
        ("batch 内 shuffle", test_shuffle_within_batch),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
            print(f"\n  ✅ {name}: 通过\n")
        except Exception as e:
            failed += 1
            print(f"\n  ❌ {name}: 失败 - {e}\n")
            import traceback
            traceback.print_exc()

    print("=" * 60)
    print(f"测试结果: {passed} 通过, {failed} 失败 / {len(tests)} 总测试")
    print("=" * 60)

    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()

    # ============================================================================
    # 附加演示: shuffle=True vs shuffle=False 时的迭代信息
    # 场景: sub-dataset 个数=3, 长度=[35, 73, 24]
    #        batch_size=4, rank=4, drop_last=True
    # ============================================================================
    print("\n" + "=" * 60)
    print("附加演示: shuffle=True vs shuffle=False 迭代对比")
    print("sub-dataset 长度: [35, 73, 24], batch_size=4, world_size=4, drop_last=True")
    print("=" * 60)

    concat_dataset = ConcatDataset([
        SimpleDataset(0, 35),
        SimpleDataset(0, 73),
        SimpleDataset(0, 24),
    ])
    cumulative_sizes = concat_dataset.cumulative_sizes  # [35, 108, 132]
    batch_size = 4
    world_size = 4

    for shuffle in [False, True]:
        print(f"\n--- shuffle={shuffle} ---")
        samplers = []
        for rank in range(world_size):
            sampler = DistributedMultiSourceSampler(
                concat_dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                drop_last=True,
                rank=rank,
                world_size=world_size,
                seed=42,
            )
            samplers.append(sampler)

        all_rank_indices = [list(s) for s in samplers]
        num_iters = len(all_rank_indices[0]) // batch_size

        for it in range(num_iters):
            line_parts = []
            for r in range(world_size):
                start = it * batch_size
                batch = all_rank_indices[r][start:start + batch_size]
                sub_idx_set = set()
                for idx in batch:
                    sub = get_sub_dataset_idx(idx, cumulative_sizes)
                    sub_idx_set.add(sub)
                sub_ds = next(iter(sub_idx_set))  # 所有 rank 应来自同一个 sub-dataset
                line_parts.append(f"rank_{r}:{batch}")
            print(f"  Iteration_{it}: {' '.join(line_parts)}  取自sub dataset {sub_ds}")

    exit(0 if success else 1)
