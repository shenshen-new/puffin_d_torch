# train.py - Puffin-D训练入口

import torch
import os

from config import CONFIG
from dataset import load_prebuilt_datasets, detect_num_targets
from model import PuffinD
from trainer import PuffinDTrainer


def main():
    print("=" * 60)
    print("Puffin-D Training")
    print("=" * 60)

    config = CONFIG

    num_targets = detect_num_targets(config)
    if config['model'].get('num_targets', 0) <= 0:
        config['model']['num_targets'] = num_targets
        print(f"自动检测 num_targets={num_targets}")

    print("\n加载预处理数据集...")
    try:
        train_loader, val_loader, test_loader = load_prebuilt_datasets(config)
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("\n请先运行数据预处理：")
        print("  python prepare_dataset.py")
        return
    except Exception as e:
        print(f"数据加载失败: {e}")
        return

    print("\n初始化模型...")
    model = PuffinD(config)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    print("\n开始训练...")
    trainer = PuffinDTrainer(model, train_loader, val_loader, config)
    trainer.train()

    if len(test_loader.dataset) > 0:
        print("\n在测试集上评估...")
        trainer.evaluate_test(test_loader)

    print("\n训练完成！")
    print(f"最佳模型: {os.path.join(config['paths']['model_dir'], 'puffin_d_best_model.pth')}")


if __name__ == "__main__":
    main()
