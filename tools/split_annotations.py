"""按 type/cluster 布局生成训练/验证标注文件（per-class 分层切分）。

数据布局：``data_root/<type_name>/<cluster_name>/*.jpg``。每个 type 内对
cluster 目录排序后依次编号为 ``label``（与 ``BalancedCategoryDataset.scan_data_root``
一致）。每个类的图片按 ``--val-ratio`` 分层切到 val，其余进 train；样本过少的
类优先保证 train 至少有 1 张。

输出两份文件到 ``--out-dir``（默认 data_root），每行格式：

    <type_name> <cluster_name>/<image_name> <label>

与 ``BalancedCategoryDataset.parse_ann_line`` 期望的格式一致。
"""
import argparse
import os
import random

IMG_EXTS = ('.jpg', '.jpeg', '.png')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('data_root', help='AllData 根目录')
    parser.add_argument('--val-ratio', type=float, default=0.15)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out-dir', default=None,
                        help='标注输出目录，默认与 data_root 相同')
    parser.add_argument('--train-name', default='train_annotations.txt')
    parser.add_argument('--val-name', default='val_annotations.txt')
    parser.add_argument(
        '--min-val-per-class', type=int, default=1,
        help='每个类至少切多少张进 val（样本足够时）。默认 1：保证每个 >=2 '
             '张的类都进 val 但不挤占小簇训练样本；设 2 可让拒识按类可测，'
             '但会让 3 张的小簇只剩 1 张训练，谨慎使用')
    return parser.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    out_dir = args.out_dir or args.data_root
    os.makedirs(out_dir, exist_ok=True)

    train_lines, val_lines = [], []
    n_train_imgs = n_val_imgs = 0
    skipped_empty = 0

    types = sorted(t for t in os.listdir(args.data_root)
                   if os.path.isdir(os.path.join(args.data_root, t)))
    for type_name in types:
        type_dir = os.path.join(args.data_root, type_name)
        clusters = sorted(c for c in os.listdir(type_dir)
                          if os.path.isdir(os.path.join(type_dir, c)))
        for label, cluster in enumerate(clusters):
            cluster_dir = os.path.join(type_dir, cluster)
            images = sorted(f for f in os.listdir(cluster_dir)
                            if f.lower().endswith(IMG_EXTS))
            if not images:
                skipped_empty += 1
                continue
            rng.shuffle(images)
            total = len(images)
            # 四舍五入按比例取，避免向下取整把 10~13 张的类压成 1 张 val。
            n_val = round(total * args.val_ratio)
            if total >= 2:
                n_val = max(n_val, 1)  # 每个 >=2 张的类都进 val
            if total >= args.min_val_per_class + 1:
                n_val = max(n_val, args.min_val_per_class)  # 足够时保证下限
            n_val = min(n_val, total - 1)  # 始终给 train 留至少 1 张
            val_imgs = images[:n_val]
            train_imgs = images[n_val:]
            for name in train_imgs:
                train_lines.append(f'{type_name} {cluster}/{name} {label}')
            for name in val_imgs:
                val_lines.append(f'{type_name} {cluster}/{name} {label}')
            n_train_imgs += len(train_imgs)
            n_val_imgs += len(val_imgs)

    train_path = os.path.join(out_dir, args.train_name)
    val_path = os.path.join(out_dir, args.val_name)
    with open(train_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(train_lines) + ('\n' if train_lines else ''))
    with open(val_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(val_lines) + ('\n' if val_lines else ''))

    print(f'types={len(types)} 跳过空类={skipped_empty}')
    print(f'train={n_train_imgs} -> {train_path}')
    print(f'val={n_val_imgs} -> {val_path}')


if __name__ == '__main__':
    main()
