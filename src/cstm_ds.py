# -*- coding: utf-8 -*-
"""
Created on Fri Jul 26 16:04:55 2024

@author: Mateo-drr
"""

from torch.utils.data import Dataset
import torch
from datasets import load_dataset
from torchvision import datasets
import albumentations as A
import numpy as np

class AlbumentationsDataset(Dataset):
    def __init__(self, dataset_name:str, split='train', augment=False, resize=True):
        self.augment = augment
        self.augmentations = []
        self.dataset_name = dataset_name

        match dataset_name:
            case "cifar100":
                self.dataset = datasets.CIFAR100(
                    '../data',
                    train=(split == 'train'),
                    download=True
                )
                self.classes = self.dataset.classes  # expose classes
                if resize:
                    self.augmentations += [A.Resize(32, 32)]
            case "stanford_dogs":
                self.dataset = load_dataset(
                    "maurice-fp/stanford-dogs",
                    split=split,
                )
                self.classes = self.dataset.features["label"].names
                if resize:
                    self.augmentations += [A.Resize(243, 243)]

        if self.augment:
            self.augmentations += [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Affine(translate_percent=(-0.1, 0.1), scale=(0.9, 1.1), rotate=(-15, 15), shear=(-10, 10), p=0.5),
                A.ColorJitter(p=0.5),
                A.ToGray(p=0.2),
                A.CoarseDropout(
                    num_holes_range=(1, 1),
                    hole_height_range=(0.25, 0.5),  # 8-16px on a 32px image
                    hole_width_range=(0.25, 0.5),
                    fill=0,
                    p=0.5
                )
            ]

        self.augmentations = A.Compose(self.augmentations)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):

        if hasattr(self.dataset, "features"):  # HF dataset
            sample = self.dataset[idx]
            img = np.array(sample["image"].convert("RGB"))  # force 3-channel
            label = sample["label"]
        else:  # torchvision dataset
            img, label = self.dataset[idx]
            img = np.array(img) # PIL → numpy [H, W, C] uint8

        img = self.augmentations(image=img)['image']

        img = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0  # [C, H, W] in [0,1]

        return img, label
