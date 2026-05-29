# trainer.py - Puffin-D训练器

import torch
import numpy as np
from scipy import stats
from tqdm import tqdm
import os
import time
import json
from losses import get_loss_function


def normalize_labels(labels, method='log1p'):
    if method == 'log1p':
        return torch.log1p(labels)
    return labels


def denormalize_labels(labels, method='log1p'):
    if method == 'log1p':
        return torch.expm1(labels)
    return labels


def compute_metrics(pred, target, num_targets):
    results = {}
    pred_np = pred.cpu().numpy()
    target_np = target.cpu().numpy()

    for t in range(num_targets):
        p = pred_np[:, t, :].flatten()
        t_vals = target_np[:, t, :].flatten()

        mask = ~(np.isnan(p) | np.isnan(t_vals) | np.isinf(p) | np.isinf(t_vals))
        p = p[mask]
        t_vals = t_vals[mask]

        if len(p) < 2:
            results[f'ch{t}'] = {'pearson': 0.0, 'spearman': 0.0, 'mse': 0.0, 'r2': 0.0}
            continue

        pearson_r, _ = stats.pearsonr(p, t_vals)
        spearman_r, _ = stats.spearmanr(p, t_vals)
        mse = float(np.mean((p - t_vals) ** 2))
        ss_res = float(np.sum((p - t_vals) ** 2))
        ss_tot = float(np.sum((t_vals - np.mean(t_vals)) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

        results[f'ch{t}'] = {
            'pearson': float(pearson_r) if not np.isnan(pearson_r) else 0.0,
            'spearman': float(spearman_r) if not np.isnan(spearman_r) else 0.0,
            'mse': mse,
            'r2': float(r2),
        }

    avg = {}
    for metric_name in ['pearson', 'spearman', 'mse', 'r2']:
        vals = [results[k][metric_name] for k in results]
        avg[metric_name] = float(np.mean(vals))

    return results, avg


class PuffinDTrainer:
    def __init__(self, model, train_loader, val_loader, config):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.training_config = config['training']

        model_dir = config['paths']['model_dir']
        log_dir = config['paths']['log_dir']
        output_dir = config['paths']['output_dir']
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)

        loss_name = self.training_config.get('loss_function', 'mse')
        self.criterion = get_loss_function(loss_name)

        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.training_config['learning_rate']
        )

        self.max_grad_norm = self.training_config.get('max_grad_norm', 1.0)

        self.device = torch.device('cuda' if torch.cuda.is_available() and
                                             config['model']['use_cuda'] else 'cpu')
        self.model.to(self.device)

        self.num_targets = config['model'].get('num_targets', 1)

        self.label_norm_method = self.training_config.get('label_normalization', 'log1p')
        self.metrics_space = self.training_config.get('metrics_space', 'normalized')

        print(f"损失函数: {loss_name}")
        print(f"归一化方式: {self.label_norm_method}")
        print(f"指标计算空间: {self.metrics_space}")

        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.patience_counter = 0
        self.history = []

    def _normalize(self, labels):
        return normalize_labels(labels, self.label_norm_method)

    def _denormalize(self, labels):
        return denormalize_labels(labels, self.label_norm_method)

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        num_batches = 0

        for sequences, targets in tqdm(self.train_loader, desc="Training"):
            sequences = sequences.to(self.device)
            targets = targets.to(self.device)
            targets_norm = self._normalize(targets)

            self.optimizer.zero_grad()
            outputs = self.model(sequences)
            loss = self.criterion(outputs, targets_norm)
            loss.backward()

            if self.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches

    def evaluate_with_loader(self, loader):
        self.model.eval()
        total_loss = 0
        num_batches = 0
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for sequences, targets in loader:
                sequences = sequences.to(self.device)
                targets = targets.to(self.device)
                targets_norm = self._normalize(targets)

                outputs = self.model(sequences)
                loss = self.criterion(outputs, targets_norm)
                total_loss += loss.item()
                num_batches += 1

                all_preds.append(outputs.cpu())
                all_targets.append(targets.cpu())

        all_preds_t = torch.cat(all_preds, dim=0)
        all_targets_t = torch.cat(all_targets, dim=0)

        avg_loss = total_loss / num_batches

        if self.metrics_space == 'original' and self.label_norm_method != 'none':
            preds_for_metrics = self._denormalize(all_preds_t)
            targets_for_metrics = all_targets_t
        else:
            preds_for_metrics = all_preds_t
            targets_for_metrics = self._normalize(all_targets_t)

        per_channel, avg_metrics = compute_metrics(preds_for_metrics, targets_for_metrics, self.num_targets)

        return avg_loss, per_channel, avg_metrics

    def train(self):
        print("Starting Puffin-D training...")
        print("=" * 60)

        total_epochs = self.training_config['num_epochs']
        log_path = os.path.join(self.config['paths']['log_dir'], 'training_log.json')

        for epoch in range(total_epochs):
            start_time = time.time()

            train_loss = self.train_epoch()
            val_loss, val_per_ch, val_avg = self.evaluate_with_loader(self.val_loader)
            train_loss_eval, train_per_ch, train_avg = self.evaluate_with_loader(self.train_loader)

            epoch_time = time.time() - start_time

            epoch_record = {
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_metrics': {'avg': train_avg, 'per_channel': train_per_ch},
                'val_metrics': {'avg': val_avg, 'per_channel': val_per_ch},
                'time': epoch_time,
            }
            self.history.append(epoch_record)

            print(f'\nEpoch {epoch + 1}/{total_epochs} | Time: {epoch_time:.1f}s')
            print(f'  Train Loss: {train_loss_eval:.4f} | Val Loss: {val_loss:.4f}')
            print(f'  Train | Pearson: {train_avg["pearson"]:.4f} | Spearman: {train_avg["spearman"]:.4f} | MSE: {train_avg["mse"]:.4f} | R2: {train_avg["r2"]:.4f}')
            print(f'  Val   | Pearson: {val_avg["pearson"]:.4f} | Spearman: {val_avg["spearman"]:.4f} | MSE: {val_avg["mse"]:.4f} | R2: {val_avg["r2"]:.4f}')

            for ch_key in sorted(val_per_ch.keys()):
                ch_idx = ch_key.replace('ch', '')
                v_ch = val_per_ch[ch_key]
                print(f'  Ch{ch_idx} Val | Pearson: {v_ch["pearson"]:.4f} | Spearman: {v_ch["spearman"]:.4f} | MSE: {v_ch["mse"]:.4f} | R2: {v_ch["r2"]:.4f}')

            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump(self.history, f, indent=2, ensure_ascii=False)

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch + 1
                self.save_checkpoint(epoch + 1, True)
                self.patience_counter = 0
                print(f'  >>> Best model! Val Loss: {val_loss:.4f} (new record at Epoch {self.best_epoch})')
            else:
                self.patience_counter += 1
                print(f'  --- Not improved. Best: Epoch {self.best_epoch} (Val Loss: {self.best_val_loss:.4f})')
                print(f'  Patience: {self.patience_counter}/{self.training_config["early_stopping_patience"]}')

            if self.patience_counter >= self.training_config['early_stopping_patience']:
                print("Early stopping triggered")
                break

            if (epoch + 1) % self.training_config['save_freq'] == 0:
                self.save_checkpoint(epoch + 1)

        print("\nPuffin-D training completed!")
        print(f"Best model: Epoch {self.best_epoch}, Val Loss: {self.best_val_loss:.4f}")

    def evaluate_test(self, test_loader):
        test_loss, per_ch, avg = self.evaluate_with_loader(test_loader)
        print(f'\nTest Results:')
        print(f'  Loss: {test_loss:.4f}')
        print(f'  Pearson: {avg["pearson"]:.4f} | Spearman: {avg["spearman"]:.4f} | MSE: {avg["mse"]:.4f} | R2: {avg["r2"]:.4f}')
        for ch_key in sorted(per_ch.keys()):
            ch_idx = ch_key.replace('ch', '')
            ch = per_ch[ch_key]
            print(f'  Ch{ch_idx} | Pearson: {ch["pearson"]:.4f} | Spearman: {ch["spearman"]:.4f} | MSE: {ch["mse"]:.4f} | R2: {ch["r2"]:.4f}')
        return test_loss, per_ch, avg

    def save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': self.best_val_loss,
            'config': self.config,
            'history': self.history,
        }

        model_dir = self.config['paths']['model_dir']
        filename = f"puffin_d_checkpoint_epoch_{epoch}.pth"
        if is_best:
            filename = "puffin_d_best_model.pth"

        save_path = os.path.join(model_dir, filename)
        torch.save(checkpoint, save_path)

        if os.path.exists(save_path):
            file_size = os.path.getsize(save_path) / 1024 / 1024
            print(f"Checkpoint saved: {save_path} ({file_size:.2f} MB)")
