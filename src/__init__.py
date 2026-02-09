from .potsdam import PotsdamDataset
from .vaihingen import VaihingenDataset
from .whuoptsar import WhuOptSarDataset
from .transform import get_train_transform, get_test_transform
from .detr_warper import DETRWarper
from torch.utils.data import Dataset, DataLoader
import sys
__all__ = [
    "PotsdamDataset",
    "VaihingenDataset",
    "WhuOptSarDataset",
    "get_train_transform",
    "get_test_transform",
]


def get_train_dataloader(
    root_dir,
    batch_size,
    dataset_name,
    crop_size
):
    if dataset_name == "potsdam":
        dataset = PotsdamDataset(root_dir, mode="train", transform=get_train_transform( crop_size=crop_size ))
    elif dataset_name == "vaihingen":
        dataset = VaihingenDataset(root_dir, mode="train", transform=get_train_transform( crop_size=crop_size))
    elif dataset_name == "whuoptsar":
        dataset = WhuOptSarDataset(root_dir, mode="train", transform=get_train_transform( crop_size=crop_size))
    else:
        raise NotImplementedError()
    
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2 if sys.platform != "win32" else 0,
        pin_memory=True ,
    )

    return dataloader


def get_test_dataloader(
    root_dir,
    batch_size,
    dataset_name,
    crop_size,
):
    if dataset_name == "potsdam":
        dataset = PotsdamDataset(root_dir, mode="val", transform=get_test_transform( crop_size=crop_size))
    elif dataset_name == "vaihingen":
        dataset = VaihingenDataset(root_dir, mode="val", transform=get_test_transform( crop_size=crop_size))
    elif dataset_name == "whuoptsar":
        dataset = WhuOptSarDataset(root_dir, mode="val", transform=get_test_transform( crop_size=crop_size))
    else:
        raise NotImplementedError()
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2 if sys.platform != "win32" else 0,
        pin_memory=True ,
    )

    return dataloader

def detr_collect_fn(batch):
    return batch

def get_train_detr_dataloader(
    root_dir,
    batch_size,
    dataset_name,
    crop_size
):
    if dataset_name == "potsdam":
        dataset = PotsdamDataset(root_dir, mode="train", transform=get_train_transform( crop_size=crop_size ))
    elif dataset_name == "vaihingen":
        dataset = VaihingenDataset(root_dir, mode="train", transform=get_train_transform( crop_size=crop_size))
    elif dataset_name == "whuoptsar":
        dataset = WhuOptSarDataset(root_dir, mode="train", transform=get_train_transform( crop_size=crop_size))
    else:
        raise NotImplementedError()
    warper = DETRWarper(dataset=dataset)
    dataloader = DataLoader(
        dataset=warper,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=detr_collect_fn,
        num_workers=2 if sys.platform != "win32" else 0,
        pin_memory=True ,
    )

    return dataloader


def get_test_detr_dataloader(
    root_dir,
    batch_size,
    dataset_name,
    crop_size,
):
    if dataset_name == "potsdam":
        dataset = PotsdamDataset(root_dir, mode="val", transform=get_test_transform( crop_size=crop_size))
    elif dataset_name == "vaihingen":
        dataset = VaihingenDataset(root_dir, mode="val", transform=get_test_transform( crop_size=crop_size))
    elif dataset_name == "whuoptsar":
        dataset = WhuOptSarDataset(root_dir, mode="val", transform=get_test_transform( crop_size=crop_size))
    else:
        raise NotImplementedError()
    warper = DETRWarper(dataset=dataset)
    dataloader = DataLoader(
        dataset=warper,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=detr_collect_fn,
        num_workers=2 if sys.platform != "win32" else 0,
        pin_memory=True ,
    )

    return dataloader