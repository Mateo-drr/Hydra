# -*- coding: utf-8 -*-
"""
Created on Fri Jul 26 17:09:10 2024

@author: Mateo-drr
"""

from src.models.vgg import VGG
import torch
import wandb
import gc
from tqdm import tqdm
from torch import nn
from sklearn.metrics import precision_score, recall_score, f1_score

from src.config import config
from src.cstm_ds import AlbumentationsDataset

if __name__ == "__main__":

    #PARAMS
    if config.threads is not None:
        torch.set_num_threads(config.threads)
        torch.set_num_interop_threads(config.threads)
    torch.backends.cudnn.benchmark = config.cudnn_bench

    # Dataset and DataLoader
    train_ds = AlbumentationsDataset(
        dataset_name=config.dataset_name, split="train", augment=True
    )
    test_ds = AlbumentationsDataset(
        dataset_name=config.dataset_name, split="test"
    )

    train_dl = torch.utils.data.DataLoader(
        train_ds,
        batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=True,
        prefetch_factor=config.prefetch_factor if config.num_workers > 0 else None,
        drop_last=False,
    )
    test_dl = torch.utils.data.DataLoader(
        test_ds, batch_size=config.batch_size, shuffle=False
    )

    config.num_classes = len(train_ds.classes)

    model = VGG(
        arch="vgg11",
        num_classes=config.num_classes,
        batch_norm=config.batch_norm,
        hydra=config.hydra,
    )

    model = model.to(config.device)
    # torch._dynamo.config.recompile_limit = 32

    # import torch._dynamo
    gc.collect()
    torch.cuda.empty_cache()

    model = torch.compile(model, mode="max-autotune", fullgraph=True)

    # Loss and Optimizer
    criterion = config.criterion(label_smoothing=0.1)
    optimizer = config.optimizer(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    if config.scheduler is not None:
        scheduler = config.scheduler(optimizer=optimizer, T_max=config.num_epochs)

    if config.wb:
        wandb.init(
            project=config.project_name,
            config=config.__dict__.copy()
        )

    arch_params = sum(p.numel() for p in model.parameters())
    print(f"Arch: {arch_params}")
    for name, module in model.named_children():
        params = sum(p.numel() for p in module.parameters())
        print(f"{name}: {params}")

    print(model)

    # Training Loop
    pbar = tqdm(range(config.num_epochs))
    for epoch in pbar:

        metrics = {}
        model.train()
        total_loss = 0
        for batch_idx, (data, target) in enumerate(train_dl):
            data, target = data.to(config.device), target.to(config.device)

            optimizer.zero_grad()

            output, imgs = model(data)

            loss = criterion(output, target)

            loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip)
            optimizer.step()

            total_loss += loss.item()

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'batch': f'{batch_idx}/{len(train_dl)}'
            })

        avg_loss = total_loss / len(train_dl)
        print(
            f"Epoch [{epoch + 1}/{config.num_epochs}] "
            f"Average Loss: {avg_loss:.4f}"
        )

        metrics["lr"] = optimizer.param_groups[0]["lr"]
        metrics["train_loss"] = avg_loss

        if config.scheduler is not None:
            scheduler.step()

        correct = 0
        total = 0
        all_preds = []
        all_targets = []
        total_loss = 0
        model.eval()
        with torch.no_grad():
            for data, target in test_dl:
                data, target = data.to(config.device), target.to(config.device)
                output, _ = model(data)
                pred = output.argmax(dim=1)
                loss = criterion(output, target)

                all_preds.extend(pred.cpu().numpy())
                all_targets.extend(target.cpu().numpy())

                correct += pred.eq(target).sum().item()
                total += target.size(0)
                total_loss += loss.item()

        accuracy = 100. * correct / total
        precision = precision_score(all_targets, all_preds, average='macro', zero_division=0)
        recall = recall_score(all_targets, all_preds, average='macro')
        metrics["f1"] = f1_score(all_targets, all_preds, average='macro')
        avg_loss = total_loss / len(test_dl)

        print(f"Valid loss: {avg_loss:.4f}, {accuracy:.2f}, {precision:.2f}, {recall:.2f}")
        metrics["valid_loss"] = avg_loss

        if config.wb:
            wandb.log(metrics)

    if config.wb:
        wandb.finish()











