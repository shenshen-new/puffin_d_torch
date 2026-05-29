# Puffin-D — Genomic Signal Prediction Model

## 1. Basic Model Information

Puffin-D is a genomic signal prediction model. It adopts a U-Net-style encoder–decoder architecture, achieving large-factor downsampling through multiple strided convolution layers, enabling efficient extraction of multi-scale features from DNA sequences and prediction of genomic signal distributions.

Unlike Puffin, the core design philosophy of Puffin-D is **prediction performance first**. It employs deeper network structures and skip connections to capture more complex sequence-to-signal mappings, making it suitable for scenarios requiring higher prediction accuracy.

## 2. Model Architecture Overview

Puffin-D adopts the classic **U-Net architecture**, consisting of an encoder, a bottleneck layer, and a decoder:

1. **Encoder**: 6 strided convolution layers, gradually reducing sequence resolution and increasing channel count. Total downsampling factor = product of all elements in `encoder_strides` (default 1×5×5×5×4×2 = **1000**)
2. **Skip connections**: pass encoder intermediate features through 1×1 convolutions to the corresponding decoder layers, preserving fine-grained information
3. **Decoder**: 5 transposed convolution layers, whose strides are the reverse of `encoder_strides[1:]`, gradually restoring sequence resolution and fusing with skip connection features
4. **Output layer**: 1×1 convolution maps features to the target number of channels, with Softplus activation ensuring non-negative output
5. **Optional downsampling (outside the U-Net)**: an additional pooling/convolution layer appended after the U-Net output, further reducing output resolution, **without affecting the U-Net internal structure**

## 3. Sequence Length and Downsampling Mechanism

### 3.1 Input Sequence Length Constraint

The input sequence length **L** of Puffin-D must satisfy:

That is, the input length must be divisible by the total product of `encoder_strides`. Under the default configuration `encoder_strides=[1,5,5,5,4,2]`, the product = 1000.

To use other lengths (e.g., 2048 bp), simply modify `encoder_strides` so that the product divides the target length. For example:

```python
# Input 2048 bp, set product = 256 (2048 / 256 = 8)
MODEL = {
    'encoder_strides': [1, 4, 4, 4, 2, 2],   # product = 256
    'decoder_strides': [2, 2, 4, 4, 4],       # reverse of encoder_strides[1:]
}
```

**Important**: after modifying `encoder_strides`, `decoder_strides` must be synchronously modified to its reverse (excluding the leading stride=1). Other parameters (channel counts, output_padding, etc.) are automatically computed and adapted by the code — no manual adjustment is needed.

### 3.2 Output Length and Downsampling

The output length of Puffin-D is determined by two factors:

```
Output length = input length / downsample_factor
```

- **U-Net itself**: the encoder compresses the input to the bottleneck layer (length = L / prod(strides)), and the decoder restores it back to the original length L. The U-Net output always equals the input length.
- **downsample_factor**: an additional downsampling layer (AvgPool1d or learnable Conv1d) appended outside the U-Net, compressing the U-Net's original-length output to the target resolution. **Does not affect the upsampling parameters inside the U-Net.**

---

## 4. Data Format Requirements

Two types of data files are required for this project:

### 4.1 Sequence Data (FASTA Format)

Sequences are provided in a FASTA file. Each entry in the file corresponds to one sequence directly fed into the model. The number of entries in the FASTA file should match the number of prepared sequences. The partitioning of sequences is done by the user.

```fasta
>seq_0001
ATCGATCGATCG...
>seq_0002
GCTAGCTAGCTA...
```

- The sequence length must be divisible by the product of `encoder_strides` (see Section 3 above)
- Sequences may only contain the four bases A, C, G, T
- Each sequence corresponds to one label sample

### 4.2 Label Data (.npy Format)

Labels are provided as a NumPy three-dimensional array in a `.npy` file, with shape **[num_sequences, label_length, num_channels]**.

- **num_sequences**: must equal the number of sequences in the FASTA file
- **label_length**: = sequence length / downsample_factor (see Section 3.2 above)
- **num_channels**: the number of signal types being predicted. The model automatically detects this dimension and configures the output layer

```python
import numpy as np
# 100 sequences, sequence length 10000, downsample_factor=1, 3 signal channels
# → label length = 10000 / 1 = 10000
labels = np.random.rand(100, 10000, 3).astype(np.float32)
np.save('labels.npy', labels)
```

Two-dimensional arrays **[num_sequences, label_length]** (single channel) are also supported and will be automatically expanded.

---

## 5. Usage Guide

### 5.1 Environment Setup

```bash
pip install -r requirements.txt
```

### 5.2 Generate Example Data (Optional)

For quick testing, you may first generate example data:

```bash
cd puffin_d
python prepare_data.py
```

This command will generate default example data in the `data/` directory:
- `data/sequences.fasta`: 100 sequences of length 10000 bp
- `data/labels.npy`: labels of shape (100, 10000, 3)

Customizable parameters:

```bash
python prepare_data.py --num_sequences 200 --channels 5 --downsample_factor 1 --random_seed 123
```

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--output_dir` | Output directory | `./data` |
| `--num_sequences` | Number of sequences to generate | 100 |
| `--sequence_length` | Sequence length (bp); must be divisible by product of encoder_strides | value from config or 10000 |
| `--channels` | Number of label channels | 3 |
| `--downsample_factor` | Additional downsampling factor | 1 (no additional downsampling) |
| `--random_seed` | Random seed | 42 |

### 5.3 Data Preprocessing

Before training, the data preprocessing script must be run first to convert the raw FASTA and .npy data into a preprocessed dataset. This allows training to load data directly, avoiding repeated data processing on every training run.

```bash
cd puffin_d
python prepare_dataset.py
```

This command reads the FASTA and label files configured in `config.py`, performs one-hot encoding and dataset splitting, and saves to the `dataset/` directory:
- `dataset/train.npz`: training set (one-hot encoded sequences + labels)
- `dataset/val.npz`: validation set
- `dataset/test.npz`: test set
- `dataset/metadata.json`: dataset metadata (number of channels, length, etc.)

Customizable parameters:

```bash
python prepare_dataset.py --fasta_file ./data/sequences.fasta --label_file ./data/labels.npy --output_dir ./dataset --sequence_length 10000 --train_ratio 0.8 --val_ratio 0.1 --test_ratio 0.1 --random_seed 42
```

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--fasta_file` | Path to the FASTA file | Read from config.py |
| `--label_file` | Path to the label .npy file | Read from config.py |
| `--output_dir` | Preprocessed dataset output directory | Read from config.py (default `./dataset`) |
| `--sequence_length` | Sequence length (bp) | Read from config.py |
| `--train_ratio` | Training set ratio | 0.8 |
| `--val_ratio` | Validation set ratio | 0.1 |
| `--test_ratio` | Test set ratio | 0.1 |
| `--random_seed` | Random seed | 42 |

### 5.4 Configure Parameters

All parameters are centrally configured in `config.py`. Modifying this file takes effect globally; parameters can also be specified via the command line:

```python
# config.py

# Data configuration
DATA = {
    'fasta_file': '.../sequences.fasta',   # FASTA file path (raw data)
    'label_file': '.../labels.npy',        # Label file path (raw data)
    'dataset_dir': '.../dataset',          # Preprocessed dataset directory (loaded during training)
    # Sequence length; must be divisible by the product of encoder_strides
    # Default 10000; options: 1000, 2000, 5000, 10000, 20000, ...
    'sequence_length': 10000,
    'train_ratio': 0.8,                    # Training set ratio
    'val_ratio': 0.1,                      # Validation set ratio
    'test_ratio': 0.1,                     # Test set ratio
    'random_seed': 42,                     # Random seed
}

# Model configuration
MODEL = {
    'num_targets': 0,                      # Number of output channels (0 = auto-detect)
    'downsample_factor': 1,                # Additional downsampling factor (outside U-Net)
    'downsample_method': 'pooling',        # Downsampling method: 'pooling' or 'linear'
    'use_cuda': True,                      # Whether to use GPU
    # --- U-Net architecture parameters (modify encoder_strides to change supported sequence length) ---
    'encoder_channels': [64, 96, 128, 128, 128, 128],  # Encoder channel counts
    'encoder_strides': [1, 5, 5, 5, 4, 2],             # Encoder strides; product = total downsampling
    'encoder_kernel_size': 17,             # Encoder convolution kernel size
    'decoder_channels': [128, 128, 128, 96, 64],       # Decoder channel counts
    'decoder_strides': [2, 4, 5, 5, 5],   # Decoder strides; = reverse of encoder_strides[1:]
    'decoder_kernel_size': 17,             # Decoder convolution kernel size
    'bottleneck_channels': 128,            # Bottleneck layer channel count
    'skip_channels': 128,                  # Skip connection channel count
}

# Training configuration
TRAINING = {
    'batch_size': 16,                      # Batch size
    'learning_rate': 0.001,                # Learning rate
    'num_epochs': 30,                      # Number of training epochs
    # Periodic backup frequency (save a checkpoint every N epochs)
    # The best model (lowest val_loss) is automatically saved every epoch, independent of this parameter
    'save_freq': 5,
    'early_stopping_patience': 20,         # Early stopping patience
    'max_grad_norm': 1.0,                  # Gradient clipping
    'loss_function': 'mse',                # Loss function: 'mse' or 'poisson'
    'label_normalization': 'log1p',        # Label normalization: 'log1p' or 'none'
    'metrics_space': 'normalized',         # Metrics space: 'normalized' or 'original'
}
```

### 5.5 Training the Model

After ensuring data preprocessing is complete, run training:

```bash
cd puffin_d
python train.py
```

The training process will:
1. Load the encoded data from the preprocessed dataset directory
2. Automatically detect the number of channels from metadata and verify that the sequence length is divisible by `prod(encoder_strides)`
3. Train and save the best model to `models/saved/puffin_d_best_model.pth`
4. Output loss + Pearson / Spearman / MSE / R2 metrics for both training and validation sets after every epoch
5. Support early stopping and gradient clipping

If data preprocessing has not been run, the training script will display an error and prompt you to run `python prepare_dataset.py` first.

### 5.6 Detailed Parameter Reference

#### Data Parameters (config.py → DATA)

| Parameter | Location | Description |
|-----------|----------|-------------|
| `fasta_file` | `DATA['fasta_file']` | FASTA file path, used by prepare_dataset.py |
| `label_file` | `DATA['label_file']` | Label .npy file path, used by prepare_dataset.py |
| `dataset_dir` | `DATA['dataset_dir']` | Preprocessed dataset directory, used by train.py |
| `sequence_length` | `DATA['sequence_length']` | Sequence length; must be divisible by the product of encoder_strides |
| `train_ratio` | `DATA['train_ratio']` | Training set ratio, default 0.8 |
| `val_ratio` | `DATA['val_ratio']` | Validation set ratio, default 0.1 |
| `test_ratio` | `DATA['test_ratio']` | Test set ratio, default 0.1 |
| `random_seed` | `DATA['random_seed']` | Random seed for reproducibility |

#### Model Parameters (config.py → MODEL)

| Parameter | Location | Description |
|-----------|----------|-------------|
| `num_targets` | `MODEL['num_targets']` | Number of output channels; set to 0 to auto-detect from the label file |
| `downsample_factor` | `MODEL['downsample_factor']` | Additional downsampling factor outside the U-Net; 1 = no downsampling |
| `downsample_method` | `MODEL['downsample_method']` | `'pooling'` (average pooling) or `'linear'` (learnable convolution) |
| `use_cuda` | `MODEL['use_cuda']` | Whether to use GPU acceleration |
| `encoder_channels` | `MODEL['encoder_channels']` | List of encoder layer channel counts |
| `encoder_strides` | `MODEL['encoder_strides']` | List of encoder layer strides; product = total downsampling factor |
| `encoder_kernel_size` | `MODEL['encoder_kernel_size']` | Encoder convolution kernel size |
| `decoder_channels` | `MODEL['decoder_channels']` | List of decoder layer channel counts |
| `decoder_strides` | `MODEL['decoder_strides']` | List of decoder layer strides; = reverse of encoder_strides[1:] |
| `decoder_kernel_size` | `MODEL['decoder_kernel_size']` | Decoder convolution kernel size |
| `bottleneck_channels` | `MODEL['bottleneck_channels']` | Bottleneck layer channel count |
| `skip_channels` | `MODEL['skip_channels']` | Skip connection channel count |

#### Training Parameters (config.py → TRAINING)

| Parameter | Location | Description |
|-----------|----------|-------------|
| `batch_size` | `TRAINING['batch_size']` | Number of training samples per batch |
| `learning_rate` | `TRAINING['learning_rate']` | Adam optimizer learning rate |
| `num_epochs` | `TRAINING['num_epochs']` | Maximum number of training epochs |
| `save_freq` | `TRAINING['save_freq']` | Periodic backup frequency; the best model is automatically saved every epoch |
| `early_stopping_patience` | `TRAINING['early_stopping_patience']` | Early stopping patience |
| `num_workers` | `TRAINING['num_workers']` | Number of data loading threads |
| `max_grad_norm` | `TRAINING['max_grad_norm']` | Maximum gradient norm for gradient clipping; prevents gradient explosion |
| `loss_function` | `TRAINING['loss_function']` | Loss function: `'mse'` (recommended with log1p normalization) or `'poisson'` |
| `label_normalization` | `TRAINING['label_normalization']` | Label normalization: `'log1p'` or `'none'` |
| `metrics_space` | `TRAINING['metrics_space']` | Metrics computation space: `'normalized'` (after normalization) or `'original'` (after inverse normalization) |

---

## 6. Detailed Architecture

### 6.1 Data Flow

The following uses the default configuration (input L=10000, encoder_strides=[1,5,5,5,4,2], downsample_factor=D) as an example. `L` denotes the generic input length, and `P = prod(encoder_strides)` denotes the total downsampling factor:

```
Input DNA sequence (4, L)              # 4-channel one-hot encoding
    │
    ▼ Encoder (total downsampling P = s1×s2×s3×s4×s5×s6)
    ├─ Enc1: Conv1d(4→64, k=17, s=1, p=8) + BN + ReLU    → (64, L)
    ├─ Enc2: Conv1d(64→96, k=17, s=s2, p=8) + BN + ReLU  → (96, L/s2)   ── Skip1
    ├─ Enc3: Conv1d(96→128, k=17, s=s3, p=8) + BN + ReLU → (128, ...)   ── Skip2
    ├─ Enc4: Conv1d→128, k=17, s=s4, p=8) + BN + ReLU    → (128, ...)   ── Skip3
    ├─ Enc5: Conv1d→128, k=17, s=s5, p=8) + BN + ReLU    → (128, ...)   ── Skip4
    └─ Enc6: Conv1d→128, k=17, s=s6, p=8) + BN + ReLU    → (128, L/P)   ── Skip5
    │
    ▼ Bottleneck layer (128, L/P)
    │
    ▼ Decoder (strides = reverse of encoder_strides[1:])
    ├─ Dec1: ConvTranspose1d(→128, s=s6, p=8) + BN + ReLU + Skip5 → ...
    ├─ Dec2: ConvTranspose1d(→128, s=s5, p=8) + BN + ReLU + Skip4 → ...
    ├─ Dec3: ConvTranspose1d(→128, s=s4, p=8) + BN + ReLU + Skip3 → ...
    ├─ Dec4: ConvTranspose1d(→96, s=s3, p=8) + BN + ReLU + Skip2  → ...
    └─ Dec5: ConvTranspose1d(→64, s=s2, p=8) + BN + ReLU + Skip1  → (64, L)
    │
    ▼ Output layer (U-Net part ends)
    Conv1d(64→C, k=1) + Softplus                              → (C, L)
    │
    ▼ Optional downsampling (outside U-Net, independent layer)
    DownsamplingLayer(downsample_factor=D)                    → (C, L/D)
    │
    Output prediction (C, L/D)         # C = num_channels, L = input length, D = downsample_factor
```

A concrete numerical example with default L=10000, P=1000, D=1:

```
Input DNA sequence (4, 10000)
    │
    ▼ Encoder
    ├─ Enc1: Conv1d(4→64, k=17, s=1, p=8) + BN + ReLU    → (64, 10000)
    ├─ Enc2: Conv1d(64→96, k=17, s=5, p=8) + BN + ReLU   → (96, 2000)   ── Skip1
    ├─ Enc3: Conv1d(96→128, k=17, s=5, p=8) + BN + ReLU  → (128, 400)   ── Skip2
    ├─ Enc4: Conv1d(128→128, k=17, s=5, p=8) + BN + ReLU → (128, 80)    ── Skip3
    ├─ Enc5: Conv1d(128→128, k=17, s=4, p=8) + BN + ReLU → (128, 20)    ── Skip4
    └─ Enc6: Conv1d(128→128, k=17, s=2, p=8) + BN + ReLU → (128, 10)    ── Skip5
    │
    ▼ Bottleneck layer (128, 10)
    │
    ▼ Decoder
    ├─ Dec1: ConvTranspose1d(128→128, k=17, s=2, p=8) + BN + ReLU + Skip5 → (128, 20)
    ├─ Dec2: ConvTranspose1d(128→128, k=17, s=4, p=8) + BN + ReLU + Skip4 → (128, 80)
    ├─ Dec3: ConvTranspose1d(128→128, k=17, s=5, p=8) + BN + ReLU + Skip3 → (128, 400)
    ├─ Dec4: ConvTranspose1d(128→96, k=17, s=5, p=8) + BN + ReLU + Skip2  → (96, 2000)
    └─ Dec5: ConvTranspose1d(96→64, k=17, s=5, p=8) + BN + ReLU + Skip1   → (64, 10000)
    │
    ▼ Output layer
    Conv1d(64→C, k=1) + Softplus                              → (C, 10000)
    │
    ▼ Optional downsampling
    DownsamplingLayer(C, 10000/D)                             → (C, 10000/D)
```

### 6.2 Layer Details (default L=10000)

#### Encoder

| Layer | Input Shape | Output Shape | Parameters |
|-------|-------------|--------------|------------|
| Enc1 | (B, 4, L) | (B, 64, L) | Conv1d(4, 64, k=17, s=1, p=8) + BN |
| Enc2 | (B, 64, L) | (B, 96, L/5) | Conv1d(64, 96, k=17, s=5, p=8) + BN |
| Enc3 | (B, 96, L/5) | (B, 128, L/25) | Conv1d(96, 128, k=17, s=5, p=8) + BN |
| Enc4 | (B, 128, L/25) | (B, 128, L/125) | Conv1d(128, 128, k=17, s=5, p=8) + BN |
| Enc5 | (B, 128, L/125) | (B, 128, L/500) | Conv1d(128, 128, k=17, s=4, p=8) + BN |
| Enc6 | (B, 128, L/500) | (B, 128, L/1000) | Conv1d(128, 128, k=17, s=2, p=8) + BN |

#### Skip Connections

| Connection | Encoder Output | After 1×1 Conv | Description |
|------------|---------------|----------------|-------------|
| Skip1 | (B, 96, L/5) | (B, 128, L/5) | Conv1d(96, 128, k=1) |
| Skip2 | (B, 128, L/25) | (B, 128, L/25) | Conv1d(128, 128, k=1) |
| Skip3 | (B, 128, L/125) | (B, 128, L/125) | Conv1d(128, 128, k=1) |
| Skip4 | (B, 128, L/500) | (B, 128, L/500) | Conv1d(128, 128, k=1) |
| Skip5 | (B, 128, L/1000) | (B, 128, L/1000) | Conv1d(128, 128, k=1) |

#### Decoder

| Layer | Input Shape | Output Shape | Parameters |
|-------|-------------|--------------|------------|
| Dec1 | (B, 128, L/1000) | (B, 128, L/500) | ConvTranspose1d(128, 128, k=17, s=2, p=8) + BN + Skip5 |
| Dec2 | (B, 128, L/500) | (B, 128, L/125) | ConvTranspose1d(128, 128, k=17, s=4, p=8) + BN + Skip4 |
| Dec3 | (B, 128, L/125) | (B, 128, L/25) | ConvTranspose1d(128, 128, k=17, s=5, p=8) + BN + Skip3 |
| Dec4 | (B, 128, L/25) | (B, 96, L/5) | ConvTranspose1d(128, 96, k=17, s=5, p=8) + BN + Skip2 |
| Dec5 | (B, 96, L/5) | (B, 64, L) | ConvTranspose1d(96, 64, k=17, s=5, p=8) + BN + Skip1 |

#### Output Layer

| Layer | Input Shape | Output Shape | Parameters |
|-------|-------------|--------------|------------|
| Conv1d | (B, 64, L) | (B, C, L) | Conv1d(64, C, k=1) |
| Softplus | (B, C, L) | (B, C, L) | — |
| Downsampling (optional) | (B, C, L) | (B, C, L/D) | AvgPool1d or Conv1d |

Where B = batch_size, C = num_targets (number of channels), L = input sequence length, D = downsample_factor.

### 6.3 Downsampling Mechanism in Detail

Puffin-D has two layers of downsampling, which do not interfere with each other:

1. **U-Net encoder downsampling** (inside the model, fixed): determined by `encoder_strides`, compressing the sequence from L to L/P (bottleneck layer). The decoder then restores it back to L. This layer is unrelated to data resolution and is purely for multi-scale feature extraction.

2. **U-Net external downsampling** (optional, controlled by `downsample_factor`): an additional AvgPool1d/Conv1d layer appended after the full U-Net output. If the target signal is itself low-resolution (e.g., one value per 5 bp), setting `downsample_factor=5` directly matches the label length.

---

## 7. Frequently Asked Questions

**Q: What input sequence lengths does Puffin-D support?**
A: The input length must be divisible by the product of all elements in `encoder_strides`. At the same time, synchronously modify `decoder_strides`.

**Q: Does downsample_factor affect the U-Net internals?**
A: No. `downsample_factor` is an additional independent downsampling layer appended after the U-Net output. The U-Net's encoding–decoding process is always L → L/P → L, independent of downsample_factor.

**Q: What is the difference between Puffin-D and Puffin?**
A: Puffin emphasizes interpretability, using three parallel branches to explicitly model features at different scales; Puffin-D emphasizes prediction performance, using a U-Net architecture with a deeper network for stronger expressive power. The two are completely independent models.

**Q: How is the number of channels determined?**
A: The model automatically detects the number of channels from the last dimension of the label file. If you have 3 signal types to predict, the label shape is (N, L, 3), and the model automatically configures the output as 3 channels.


## 8. References
Kseniia Dudnyk et al., "Sequence basis of transcription initiation in the human genome". *Science* 384, eadj0116 (2024). DOI: [10.1126/science.adj0116](https://doi.org/10.1126/science.adj0116)
