# prepare_dataset.py - Puffin-D数据预处理脚本
# 读取FASTA+.npy原始数据，进行one-hot编码和数据集划分，保存为预处理数据集

import argparse
import numpy as np
import os
import json
from sklearn.model_selection import train_test_split

from dataset import parse_fasta, sequence_to_onehot, load_labels


def prepare_dataset(fasta_file, label_file, output_dir,
                    sequence_length=10000, train_ratio=0.8, val_ratio=0.1,
                    test_ratio=0.1, random_seed=42):
    np.random.seed(random_seed)

    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("Puffin-D 数据预处理")
    print("=" * 60)

    print(f"\n[1/5] 读取FASTA文件: {fasta_file}")
    if not os.path.exists(fasta_file):
        raise FileNotFoundError(f"FASTA文件不存在: {fasta_file}")

    seq_ids, sequences = parse_fasta(fasta_file)
    print(f"  加载了 {len(sequences)} 条序列")

    print(f"\n[2/5] 过滤序列 (要求长度: {sequence_length})")
    sequence_length = int(sequence_length)
    valid_sequences = []
    valid_indices = []
    for i, seq in enumerate(sequences):
        if len(seq) == sequence_length:
            valid_sequences.append(seq)
            valid_indices.append(i)
        elif len(seq) > sequence_length:
            valid_sequences.append(seq[:sequence_length])
            valid_indices.append(i)
        else:
            print(f"  警告: 序列 {seq_ids[i]} 长度({len(seq)})小于要求({sequence_length})，已跳过")

    sequences = valid_sequences
    seq_ids = [seq_ids[i] for i in valid_indices]
    print(f"  过滤后保留 {len(sequences)} 条序列")

    if len(sequences) == 0:
        raise ValueError("没有有效的序列数据！")

    print(f"\n[3/5] One-hot编码序列...")
    encoded_sequences = []
    for i, seq in enumerate(sequences):
        onehot = sequence_to_onehot(seq)
        encoded_sequences.append(onehot)
        if (i + 1) % 50 == 0:
            print(f"  已编码 {i + 1}/{len(sequences)} 条序列")

    encoded_sequences = np.stack(encoded_sequences, axis=0).astype(np.float32)
    print(f"  编码完成，形状: {encoded_sequences.shape}")

    print(f"\n[4/5] 加载标签: {label_file}")
    if not os.path.exists(label_file):
        raise FileNotFoundError(f"标签文件不存在: {label_file}")

    labels, num_targets = load_labels(label_file)
    print(f"  标签形状: {labels.shape}, 通道数: {num_targets}")

    if len(sequences) != labels.shape[0]:
        raise ValueError(f"序列数量({len(sequences)})与标签数量({labels.shape[0]})不匹配")

    print(f"\n[5/5] 划分数据集并保存...")
    total = len(sequences)
    indices = list(range(total))

    train_indices, temp_indices = train_test_split(
        indices, train_size=train_ratio, random_state=random_seed
    )

    val_ratio_adjusted = val_ratio / (val_ratio + test_ratio) if (val_ratio + test_ratio) > 0 else 0.5
    val_indices, test_indices = train_test_split(
        temp_indices, train_size=val_ratio_adjusted, random_state=random_seed
    )

    train_sequences = encoded_sequences[train_indices]
    train_labels = labels[train_indices]
    val_sequences = encoded_sequences[val_indices]
    val_labels = labels[val_indices]
    test_sequences = encoded_sequences[test_indices]
    test_labels = labels[test_indices]

    np.savez_compressed(os.path.join(output_dir, 'train.npz'),
                        sequences=train_sequences, labels=train_labels)
    np.savez_compressed(os.path.join(output_dir, 'val.npz'),
                        sequences=val_sequences, labels=val_labels)
    np.savez_compressed(os.path.join(output_dir, 'test.npz'),
                        sequences=test_sequences, labels=test_labels)

    metadata = {
        'num_samples': total,
        'num_targets': int(num_targets),
        'sequence_length': int(encoded_sequences.shape[2]),
        'label_length': int(labels.shape[2]),
        'train_size': len(train_indices),
        'val_size': len(val_indices),
        'test_size': len(test_indices),
        'train_ratio': train_ratio,
        'val_ratio': val_ratio,
        'test_ratio': test_ratio,
        'random_seed': random_seed,
        'fasta_file': os.path.abspath(fasta_file),
        'label_file': os.path.abspath(label_file),
    }

    with open(os.path.join(output_dir, 'metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\n预处理完成！")
    print(f"  输出目录: {output_dir}")
    print(f"  训练集: {len(train_indices)} 条")
    print(f"  验证集: {len(val_indices)} 条")
    print(f"  测试集: {len(test_indices)} 条")
    print(f"  通道数: {num_targets}")
    print(f"\n保存的文件:")
    print(f"  {os.path.join(output_dir, 'train.npz')}")
    print(f"  {os.path.join(output_dir, 'val.npz')}")
    print(f"  {os.path.join(output_dir, 'test.npz')}")
    print(f"  {os.path.join(output_dir, 'metadata.json')}")
    print(f"\n请确认config.py中数据路径配置正确：")
    print(f"  DATA['dataset_dir'] = r'{os.path.abspath(output_dir)}'")


def main():
    parser = argparse.ArgumentParser(description='Puffin-D数据预处理工具')
    parser.add_argument('--fasta_file', type=str, default=None,
                        help='FASTA序列文件路径')
    parser.add_argument('--label_file', type=str, default=None,
                        help='标签.npy文件路径')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='预处理数据集输出目录')
    parser.add_argument('--sequence_length', type=int, default=10000,
                        help='序列长度(bp)（默认10000，Puffin-D固定）')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                        help='训练集比例（默认0.8）')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                        help='验证集比例（默认0.1）')
    parser.add_argument('--test_ratio', type=float, default=0.1,
                        help='测试集比例（默认0.1）')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='随机种子（默认42）')

    args = parser.parse_args()

    from config import CONFIG

    if args.fasta_file is None:
        args.fasta_file = CONFIG['data']['fasta_file']
    if args.label_file is None:
        args.label_file = CONFIG['data']['label_file']
    if args.output_dir is None:
        args.output_dir = CONFIG['data'].get('dataset_dir',
                                              os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset'))

    prepare_dataset(
        fasta_file=args.fasta_file,
        label_file=args.label_file,
        output_dir=args.output_dir,
        sequence_length=args.sequence_length,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.random_seed
    )


if __name__ == "__main__":
    main()
