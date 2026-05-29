# config.py - Puffin-D项目统一配置文件
# 所有参数在此文件中修改，整个项目自动生效

import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ==================== 数据配置 ====================
DATA = {
    # FASTA序列文件路径（原始数据，供prepare_dataset.py使用）
    'fasta_file': os.path.join(PROJECT_ROOT, 'data', 'sequences.fasta'),
    # 标签.npy文件路径（原始数据，供prepare_dataset.py使用）
    # 标签格式：形状为 [序列条数, 下采样后长度, 通道数] 的三维numpy数组
    # 对于Puffin-D：输入10000bp，编码器总下采样1000倍，瓶颈层长度10
    # 标签长度 = 10000 / downsample_factor（默认为1，即10000）
    'label_file': os.path.join(PROJECT_ROOT, 'data', 'labels.npy'),
    # 预处理数据集目录（由prepare_dataset.py生成，供train.py使用）
    'dataset_dir': os.path.join(PROJECT_ROOT, 'dataset'),
    # 序列长度（bp），必须是编码器总下采样因子的整数倍
    # 当前编码器步长=[1,5,5,5,4,2]，总下采样=1000
    # 可选长度：1000, 2000, 3000, ..., 10000, 20000, ...
    'sequence_length': 10000,
    # 数据集划分比例
    'train_ratio': 0.8,
    'val_ratio': 0.1,
    'test_ratio': 0.1,
    # 随机种子
    'random_seed': 42,
}

# ==================== 模型配置 ====================
MODEL = {
    # 输出通道数（0表示从标签文件自动检测，自动读取.npy最后一个维度）
    'num_targets': 0,
    # 降采样因子（1表示不额外降采样，Puffin-D编码器本身已有1000倍下采样）
    'downsample_factor': 4,
    # 降采样方式：'pooling'(平均池化) 或 'linear'(可学习卷积)
    'downsample_method': 'linear',
    # 是否使用CUDA
    'use_cuda': True,
    # ---- 以下为Puffin-D模型特有参数 ----
    # 编码器通道数序列
    'encoder_channels': [64, 96, 128, 128, 128, 128],
    # 编码器步长序列（总下采样因子 = 5*5*5*4*2 = 1000）
    'encoder_strides': [1, 4, 4, 2, 2, 2],
    # 编码器卷积核大小
    'encoder_kernel_size': 17,
    # 解码器通道数序列
    'decoder_channels': [128, 128, 128, 96, 64],
    # 解码器步长序列
    'decoder_strides': [2, 2, 2, 4, 4],
    # 解码器卷积核大小
    'decoder_kernel_size': 17,
    # 瓶颈层通道数
    'bottleneck_channels': 128,
    # 跳跃连接通道数
    'skip_channels': 128,
}

# ==================== 训练配置 ====================
TRAINING = {
    # 批大小
    'batch_size': 16,
    # 学习率
    'learning_rate': 0.001,
    # 训练轮数
    'num_epochs': 30,
    # 周期性备份频率（每N个epoch额外保存一份checkpoint，训练中断后可从最近的备份恢复）
    # 注意：最佳模型（val_loss最低的）每个epoch都会自动保存，不依赖此参数
    'save_freq': 5,
    # 早停耐心值
    'early_stopping_patience': 20,
    # 数据加载线程数
    'num_workers': 0,
    # 梯度裁剪最大值
    'max_grad_norm': 1.0,
    # 损失函数：'poisson' 或 'mse'
    # 使用log1p归一化时建议用'mse'，原始计数数据建议用'poisson'
    'loss_function': 'mse',
    # 标签归一化方式：'log1p' 或 'none'
    'label_normalization': 'log1p',
    # 评估指标计算空间：'normalized'(归一化后) 或 'original'(反归一化后)
    'metrics_space': 'normalized',
}

# ==================== 路径配置 ====================
PATHS = {
    # 模型保存目录
    'model_dir': os.path.join(PROJECT_ROOT, 'models', 'saved'),
    # 日志目录
    'log_dir': os.path.join(PROJECT_ROOT, 'logs'),
    # 输出目录
    'output_dir': os.path.join(PROJECT_ROOT, 'outputs'),
}

# ==================== 组合配置 ====================
CONFIG = {
    'data': DATA,
    'model': MODEL,
    'training': TRAINING,
    'paths': PATHS,
}
