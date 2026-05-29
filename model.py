# model.py - Puffin-D模型

import torch
import torch.nn as nn
import numpy as np

try:
    from torch_fftconv import FFTConv1d
    _FFTCONV_AVAILABLE = True
except ImportError:
    _FFTCONV_AVAILABLE = False
    FFTConv1d = None


def _get_conv1d(in_channels, out_channels, kernel_size, padding, use_fft=True):
    if use_fft and _FFTCONV_AVAILABLE and kernel_size >= 32:
        return FFTConv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
    else:
        return nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)


class DownsamplingLayer(nn.Module):
    def __init__(self, channels, downsample_factor, method='pooling'):
        super(DownsamplingLayer, self).__init__()
        self.downsample_factor = downsample_factor
        self.method = method

        if downsample_factor <= 1:
            self.layer = None
        elif method == 'pooling':
            self.layer = nn.AvgPool1d(kernel_size=downsample_factor, stride=downsample_factor)
        elif method == 'linear':
            self.layer = nn.Conv1d(
                channels, channels,
                kernel_size=downsample_factor,
                stride=downsample_factor,
                bias=True
            )
        else:
            raise ValueError(f"Unknown downsampling method: {method}, choose 'pooling' or 'linear'")

    def forward(self, x):
        if self.layer is None:
            return x
        return self.layer(x)


class PuffinD(nn.Module):
    def __init__(self, config):
        super(PuffinD, self).__init__()

        self.config = config
        model_config = config['model']

        num_targets = model_config.get('num_targets', 1)
        self.num_targets = num_targets

        downsample_factor = model_config.get('downsample_factor', 1)
        self.downsample_factor = downsample_factor

        downsample_method = model_config.get('downsample_method', 'pooling')
        self.downsample_method = downsample_method

        encoder_channels = model_config.get('encoder_channels', [64, 96, 128, 128, 128, 128])
        encoder_strides = model_config.get('encoder_strides', [1, 5, 5, 5, 4, 2])
        encoder_kernel_size = model_config.get('encoder_kernel_size', 17)
        decoder_channels = model_config.get('decoder_channels', [128, 128, 128, 96, 64])
        decoder_strides = model_config.get('decoder_strides', [2, 4, 5, 5, 5])
        decoder_kernel_size = model_config.get('decoder_kernel_size', 17)

        sequence_length = config['data'].get('sequence_length', 10000)

        total_downsample = 1
        for s in encoder_strides:
            total_downsample *= s
        self.encoder_total_downsample = total_downsample

        if sequence_length % total_downsample != 0:
            raise ValueError(
                f"序列长度({sequence_length})必须是编码器总下采样因子({total_downsample})的整数倍。"
                f"当前编码器步长序列为{encoder_strides}，总下采样={total_downsample}。"
                f"可选长度: {total_downsample}, {2*total_downsample}, {5*total_downsample}, "
                f"{10*total_downsample}, {20*total_downsample}, ..."
            )

        # 计算编码器每层输出长度
        enc_lengths = [sequence_length]
        for stride in encoder_strides:
            enc_lengths.append(enc_lengths[-1] // stride)

        # 计算解码器每层output_padding以确保维度对齐
        # 解码器逆序恢复编码器的维度
        decoder_output_paddings = []
        for i in range(len(decoder_strides)):
            enc_in_len = enc_lengths[-(i + 2)]
            enc_out_len = enc_lengths[-(i + 1)]
            stride = decoder_strides[i]
            padding = decoder_kernel_size // 2
            dec_out_len = (enc_out_len - 1) * stride - 2 * padding + decoder_kernel_size
            output_padding = enc_in_len - dec_out_len
            output_padding = max(0, min(output_padding, stride - 1))
            decoder_output_paddings.append(output_padding)

        # 编码器
        self.uplblocks = nn.ModuleList()
        in_ch = 4
        for i, (out_ch, stride) in enumerate(zip(encoder_channels, encoder_strides)):
            padding = encoder_kernel_size // 2
            self.uplblocks.append(nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=encoder_kernel_size,
                          stride=stride, padding=padding),
                nn.BatchNorm1d(out_ch)
            ))
            in_ch = out_ch

        # 解码器（带output_padding确保维度对齐）
        self.downlblocks = nn.ModuleList()
        for i, (out_ch, stride) in enumerate(zip(decoder_channels, decoder_strides)):
            padding = decoder_kernel_size // 2
            op = decoder_output_paddings[i]
            self.downlblocks.append(nn.Sequential(
                nn.ConvTranspose1d(in_ch, out_ch, kernel_size=decoder_kernel_size,
                                   stride=stride, padding=padding, output_padding=op),
                nn.BatchNorm1d(out_ch)
            ))
            in_ch = out_ch

        # 跳跃连接：投影到对应解码器层的输出通道数
        skip_target_channels = list(reversed(decoder_channels))
        self.skip_convs = nn.ModuleList()
        for j, enc_ch in enumerate(encoder_channels[1:]):
            self.skip_convs.append(nn.Conv1d(enc_ch, skip_target_channels[j], kernel_size=1))

        # 输出层
        self.output_conv = nn.Conv1d(decoder_channels[-1], num_targets, kernel_size=1)
        self.activation = nn.Softplus()

        # 额外降采样层
        if downsample_factor > 1:
            self.downsample = DownsamplingLayer(num_targets, downsample_factor, downsample_method)
        else:
            self.downsample = None

        self.use_cuda = model_config.get('use_cuda', False)
        if self.use_cuda:
            self.cuda()

        print(f"Puffin-D model initialized:")
        print(f"  num_targets: {num_targets}")
        print(f"  encoder_total_downsample: {total_downsample}")
        print(f"  downsample_factor: {downsample_factor}")
        print(f"  downsample_method: {downsample_method}")
        print(f"  bottleneck_length: {sequence_length // total_downsample}")
        print(f"  decoder_output_paddings: {decoder_output_paddings}")

    def forward(self, x):
        # 编码器 + 跳跃连接
        skip_outputs = []
        enc = x
        for i, block in enumerate(self.uplblocks):
            enc = block(enc)
            enc = torch.relu(enc)
            if i > 0 and i - 1 < len(self.skip_convs):
                skip_outputs.append(self.skip_convs[i - 1](enc))

        # 解码器 + 跳跃连接融合
        dec = enc
        for i, block in enumerate(self.downlblocks):
            dec = block(dec)
            dec = torch.relu(dec)
            if i < len(skip_outputs):
                skip = skip_outputs[-(i + 1)]
                if dec.shape[2] == skip.shape[2]:
                    dec = dec + skip
                elif dec.shape[2] >= skip.shape[2]:
                    diff = dec.shape[2] - skip.shape[2]
                    start = diff // 2
                    padded_skip = torch.zeros_like(dec)
                    padded_skip[:, :, start:start + skip.shape[2]] = skip
                    dec = dec + padded_skip
                else:
                    diff = skip.shape[2] - dec.shape[2]
                    start = diff // 2
                    dec = dec + skip[:, :, start:start + dec.shape[2]]

        # 输出
        y_pred = self.output_conv(dec)
        y_pred = self.activation(y_pred)

        # 额外降采样
        if self.downsample is not None:
            y_pred = self.downsample(y_pred)

        return y_pred

    def save_model(self, path):
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config
        }, path)

    def load_model(self, path):
        checkpoint = torch.load(path, map_location='cpu')
        self.load_state_dict(checkpoint['model_state_dict'])
        self.config = checkpoint['config']
