# dataset.py - Puffin-D数据集加载

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import json


class PrebuiltDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.sequences[idx]), torch.FloatTensor(self.labels[idx])


def parse_fasta(fasta_file):
    sequences = []
    seq_ids = []
    current_id = None
    current_seq = []

    with open(fasta_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                if current_id is not None:
                    sequences.append(''.join(current_seq))
                    seq_ids.append(current_id)
                current_id = line[1:].split()[0]
                current_seq = []
            elif line:
                current_seq.append(line.upper())

        if current_id is not None:
            sequences.append(''.join(current_seq))
            seq_ids.append(current_id)

    return seq_ids, sequences


def sequence_to_onehot(sequence):
    base_to_index = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    onehot = np.zeros((4, len(sequence)), dtype=np.float32)
    for i, base in enumerate(sequence.upper()):
        if base in base_to_index:
            onehot[base_to_index[base], i] = 1.0
    return onehot


def load_labels(label_file):
    labels = np.load(label_file)

    if labels.ndim == 2:
        labels = labels[:, np.newaxis, :]
        num_targets = 1
    elif labels.ndim == 3:
        num_targets = labels.shape[2]
        labels = np.transpose(labels, (0, 2, 1))
    else:
        raise ValueError(f"标签文件维度不支持: {labels.shape}，期望2维(N,L)或3维(N,L,C)")

    return labels.astype(np.float32), num_targets


def detect_num_targets(config):
    num_targets_config = config['model'].get('num_targets', 0)
    if num_targets_config > 0:
        return num_targets_config

    dataset_dir = config['data'].get('dataset_dir', '')
    meta_path = os.path.join(dataset_dir, 'metadata.json')
    if os.path.exists(meta_path):
        with open(meta_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        return metadata.get('num_targets', 1)

    label_file = config['data']['label_file']
    if os.path.exists(label_file):
        labels = np.load(label_file)
        if labels.ndim == 2:
            return 1
        elif labels.ndim == 3:
            return labels.shape[2]

    return 1


def load_prebuilt_datasets(config):
    dataset_dir = config['data'].get('dataset_dir', '')
    if not dataset_dir or not os.path.exists(dataset_dir):
        raise FileNotFoundError(
            f"预处理数据集目录不存在: {dataset_dir}\n"
            f"请先运行 python prepare_dataset.py 生成预处理数据集"
        )

    meta_path = os.path.join(dataset_dir, 'metadata.json')
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"数据集元信息文件不存在: {meta_path}\n"
            f"请先运行 python prepare_dataset.py 生成预处理数据集"
        )

    with open(meta_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    num_targets = metadata['num_targets']
    sequence_length = metadata['sequence_length']
    label_length = metadata['label_length']

    print(f"加载预处理数据集: {dataset_dir}")
    print(f"  序列长度: {sequence_length}, 标签长度: {label_length}, 通道数: {num_targets}")

    config['model']['num_targets'] = num_targets

    train_data = np.load(os.path.join(dataset_dir, 'train.npz'))
    val_data = np.load(os.path.join(dataset_dir, 'val.npz'))
    test_data = np.load(os.path.join(dataset_dir, 'test.npz'))

    train_dataset = PrebuiltDataset(train_data['sequences'], train_data['labels'])
    val_dataset = PrebuiltDataset(val_data['sequences'], val_data['labels'])
    test_dataset = PrebuiltDataset(test_data['sequences'], test_data['labels'])

    print(f"  训练集: {len(train_dataset)}, 验证集: {len(val_dataset)}, 测试集: {len(test_dataset)}")

    training_config = config['training']
    batch_size = training_config.get('batch_size', 16)
    num_workers = training_config.get('num_workers', 0)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader
