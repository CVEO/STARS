from torch.utils.data import Dataset
import os
import cv2
import numpy as np

class PotsdamDataset(Dataset):
    """
    Potsdam dataset
    """
    
    ID2LABEL = {
        0: 'Impervious  Surface',
        1: 'Building',
        2: 'Low Vegetation',
        3: 'Tree',
        4: 'Car',
        5: 'Clutter',
    }
    LABEL2ID = {v: k for k, v in ID2LABEL.items()}
    
    def __init__(self, root_dir, mode='train', transform=None):
        self.root_dir = root_dir
        self.mode = mode
        self.load_fns()
        self.transform = transform
    def load_fns(self):
        rgb_dir = os.path.join(self.root_dir, 'img_dir', self.mode)
        gt_dir = os.path.join(self.root_dir, 'ann_dir', self.mode)
        depth_dir = os.path.join(self.root_dir, 'dep_dir', self.mode)
        fns = []
        for fn in os.listdir(rgb_dir):
            if fn.endswith('.png') and (not fn.startswith('val_')):
                if os.path.exists(os.path.join(gt_dir, fn)) and os.path.exists(os.path.join(depth_dir, fn)):
                    fns.append(fn)
                else:
                    print(f"Missing file: {fn}")

        print(f"Loaded {len(fns)} files for mode {self.mode}")
        self.fns = fns
        
    def __len__(self):
        return len(self.fns)
    
    
    def __getitem__(self, idx):
        fn = self.fns[idx]
        rgb_path = os.path.join(self.root_dir, 'img_dir', self.mode, fn)
        gt_path = os.path.join(self.root_dir, 'ann_dir', self.mode, fn)
        depth_path = os.path.join(self.root_dir, 'dep_dir', self.mode, fn)
        
        rgb = cv2.imread(rgb_path)
        gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        depth = cv2.imread(depth_path, cv2.IMREAD_COLOR)
        
        gt[gt == 0] = 255
        gt = gt - 1
        gt[gt == 254] = 255
        if np.all(gt==255):
            print(fn)
            print(gt_path)
            return self.__getitem__(np.random.randint(0, len(self.fns)))
        if self.transform:
            augmented = self.transform(image=rgb, mask=gt, depth=depth)
            rgb = augmented['image']
            gt = augmented['mask']
            depth = augmented['depth']
        
    
        return rgb, gt, depth

