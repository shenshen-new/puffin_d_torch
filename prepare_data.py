# prepare_data.py - Puffin-D示例数据生成脚本

import argparse
import numpy as np
import os


def generate_biological_sequence(length, gc_content=0.4):
    at_prob = (1 - gc_content) / 2
    gc_prob = gc_content / 2
    bases = ['A', 'C', 'G', 'T']
    probs = [at_prob, gc_prob, gc_prob, at_prob]
    sequence = ''.join(np.random.choice(bases, length, p=probs))
    return sequence


def insert_motif(sequence, motif, position):
    seq_list = list(sequence)
    for i, base in enumerate(motif):
        if position + i < len(seq_list):
            seq_list[position + i] = base
    return ''.join(seq_list)


def create_signal(label_length, num_peaks):
    signal = np.zeros(label_length, dtype=np.float32)

    for _ in range(num_peaks):
        pos = np.random.randint(0, label_length)
        width = np.random.uniform(0.5, 2.0)
        height = np.random.uniform(10, 3000)
        x = np.arange(label_length)
        peak = np.exp(-(x - pos) ** 2 / (2 * width ** 2)) * height
        signal += peak

    noise = np.random.normal(0, 5.0, label_length).astype(np.float32)
    signal += noise
    signal = np.clip(signal, 0, None)

    return signal


def generate_example_data(output_dir, num_sequences=100, sequence_length=10000,
                          channels=3, downsample_factor=1, random_seed=42):
    np.random.seed(random_seed)

    os.makedirs(output_dir, exist_ok=True)

    fasta_file = os.path.join(output_dir, "sequences.fasta")
    label_file = os.path.join(output_dir, "labels.npy")

    label_length = sequence_length // downsample_factor
    labels_list = []

    motif_pool = [
        'TATAAA', 'CCAAT', 'GGCGGG', 'GGGCGG', 'CGCCAT',
        'GGAATG', 'ATTGGG', 'CCGCCC', 'ATGCAA', 'CACGTG'
    ]

    with open(fasta_file, 'w') as f:
        for i in range(num_sequences):
            gc_content = np.random.uniform(0.35, 0.6)
            sequence = generate_biological_sequence(sequence_length, gc_content)

            num_motifs = np.random.randint(2, 8)
            for _ in range(num_motifs):
                motif = np.random.choice(motif_pool)
                pos = np.random.randint(0, sequence_length - len(motif))
                sequence = insert_motif(sequence, motif, pos)

            seq_id = f"seq_{i + 1:04d}"
            f.write(f">{seq_id}\n")
            for j in range(0, len(sequence), 80):
                f.write(sequence[j:j + 80] + "\n")

            channel_signals = []
            for c in range(channels):
                num_peaks = np.random.randint(3, 15)
                signal = create_signal(label_length, num_peaks)
                channel_signals.append(signal)

            label = np.stack(channel_signals, axis=-1)
            labels_list.append(label)

            if (i + 1) % 20 == 0:
                print(f"已生成 {i + 1}/{num_sequences} 条序列")

    labels = np.stack(labels_list, axis=0).astype(np.float32)
    np.save(label_file, labels)

    print(f"\n数据生成完成:")
    print(f"  FASTA文件: {fasta_file}")
    print(f"  标签文件: {label_file}")
    print(f"  序列数量: {num_sequences}")
    print(f"  序列长度: {sequence_length}")
    print(f"  通道数: {channels}")
    print(f"  降采样因子: {downsample_factor}")
    print(f"  标签长度: {label_length}")
    print(f"  标签形状: {labels.shape} [N, L_label, C]")

    return fasta_file, label_file


def main():
    parser = argparse.ArgumentParser(description='Puffin-D示例数据生成工具')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='输出目录（默认为项目下data/目录）')
    parser.add_argument('--num_sequences', type=int, default=100,
                        help='生成序列数量（默认100）')
    parser.add_argument('--sequence_length', type=int, default=10000,
                        help='序列长度bp（默认10000，Puffin-D固定）')
    parser.add_argument('--channels', type=int, default=3,
                        help='标签通道数（默认3）')
    parser.add_argument('--downsample_factor', type=int, default=1,
                        help='额外降采样因子（默认1，不额外降采样）')
    parser.add_argument('--random_seed', type=int, default=42,
                        help='随机种子（默认42）')

    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

    print("=" * 60)
    print("Puffin-D示例数据生成工具")
    print("=" * 60)

    generate_example_data(
        output_dir=args.output_dir,
        num_sequences=args.num_sequences,
        sequence_length=args.sequence_length,
        channels=args.channels,
        downsample_factor=args.downsample_factor,
        random_seed=args.random_seed
    )

    print(f"\n生成完毕！请确认config.py中数据路径配置正确：")
    print(f"  DATA['fasta_file'] = r'{os.path.join(args.output_dir, 'sequences.fasta')}'")
    print(f"  DATA['label_file'] = r'{os.path.join(args.output_dir, 'labels.npy')}'")


if __name__ == "__main__":
    main()
