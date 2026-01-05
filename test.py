# from app.droid_wm.datasets.robot_video_dataset import RobotVideoDataset
from PIL import Image
import numpy as np
from tqdm import tqdm
# eval droid
from logging import getLogger
from math import ceil
import numpy as np
import torch.utils.data
import time
import matplotlib.pyplot as plt
from robot_video_dataset import RobotVideoDataset
import yaml
import copy

import torch
import torchvision.transforms.functional as F


class VideoTransform:
    def __init__(self, size: int = 256, keep_aspect: bool = False):
        """
        size: output height/width (square)
        keep_aspect:
          - False: resize directly to (size, size) (no crop, may distort aspect)
          - True:  resize shorter side to size, then center-crop to (size, size)
        """
        self.size = size
        self.keep_aspect = keep_aspect
        self.IMAGENET_MEAN = (0.485, 0.456, 0.406)
        self.IMAGENET_STD  = (0.229, 0.224, 0.225)

    def __call__(self, x: np.ndarray) -> torch.Tensor:
        """
        x: (T,H,W,C) uint8 numpy array in [0,255]
        returns: (T,3,size,size) float32 torch tensor, ImageNet-normalized
        """
        if not isinstance(x, np.ndarray):
            raise TypeError(f"Expected numpy.ndarray, got {type(x)}")
        if x.ndim != 4 or x.shape[-1] != 3:
            raise ValueError(f"Expected shape (T,H,W,3), got {x.shape}")
        if x.dtype != np.uint8:
            raise TypeError(f"Expected dtype uint8, got {x.dtype}")

        # numpy -> torch (T,H,W,C) -> (T,C,H,W), float in [0,1]
        t = torch.from_numpy(x)  # uint8, CPU
        t = t.permute(0, 3, 1, 2).contiguous()
        t = t.to(dtype=torch.float32).div_(255.0)

        if self.keep_aspect:
            t = F.resize(t, self.size, antialias=True)               # shorter side -> size
            t = F.center_crop(t, [self.size, self.size])
        else:
            t = F.resize(t, [self.size, self.size], antialias=True)  # exact square resize

        t = F.normalize(t, self.IMAGENET_MEAN, self.IMAGENET_STD)
        return t



augs = {
    'random_horizontal_flip': False,
    'random_resize_aspect_ratio': [0.75, 1.33],
    'random_resize_scale': [1.777, 1.777],
    'reprob': 0.0,
    'auto_augment': False,
    'motion_shift': False,
    'crop_size': 256
}

# transforms = make_transforms(**augs)
# Not the transform used during actual training. just something to debug with
transforms = VideoTransform(size=256, keep_aspect=False)

##################### DROID TRAIN ######################


# level 2
train_kwargs = {
    'frames_per_clip': 3,
    'min_length_to_drop': 11,
    'read_intermediate_frames': False,
    'cw_path': '/checkpoint/amaia/video/data/droid/1.0.1/',
    'raw_fps': 60,
    'view_map': {'left': 0, 'right': 1},
    'cameras': ['left|right'],
    # l2 only below
    'level_2': True,
    'max_window_s': 4,
    'min_fps': 5,
    'max_fps': 10,
    'l2_chunked_actions': True,
}

train_dataset_droid = RobotVideoDataset(
    dataset_name='DROID_objectstore',
    transform=transforms,
    **train_kwargs,
)


##################### Iteration ######################

dataset = train_dataset_droid

iterations = 2
indices = np.random.choice(len(dataset), size=iterations, replace=False)

start_time = time.time()

for idx, og_idx in tqdm(enumerate(indices)):
    buffer, prenorm_buffer, action, actions_mask, state, camera_extrinsics, padding_mask, view_list, start, traj_names, index = dataset[og_idx]

    # action (T, chunk_t, action_dim)
    # actions_mask (T, chunk_t)
    

end_time = time.time()
print(f"Elapsed time: {end_time - start_time:.4f} seconds")
