# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import json
import os
import re
import shutil
import tempfile
import importlib
from logging import getLogger
from filelock import FileLock
from math import ceil
import concurrent.futures
import random

import h5py
import einops
import numpy as np
import pandas as pd
import torch
import torch.utils.data
from decord import VideoReader, cpu
from scipy.spatial.transform import Rotation
from typing import List, Tuple

logger = getLogger()
MAX_RETRIES = 4

class ConfigurationError(Exception):
    pass


class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        data_path=None,
        cameras=None,
        view_map=None,
        dataset_name=None,
        raw_fps=60,
        frames_per_clip=16,
        fps=5,
        min_fps=None,
        min_length_to_drop=16,
        read_intermediate_frames=False,
        intermediate_frames_fps=30,
        transform=None,
        cw_path=None,
        debug_log=False,
        min_size=None,
        filter_samples_func=None,
        filter_samples_func_kwargs=None,
        # level 2 params
        level_2=False,
        level_2_v2=False,
        max_window_s:float=3.5,
        max_fps:int=5,
        l2_chunked_actions:bool=False,
        max_chunk:int=9999999,
        copy_videos:bool=False, # for debugging
    ):
        self.cw_path = cw_path
        self.frames_per_clip = frames_per_clip
        self.intermediate_frames_fps = intermediate_frames_fps
        self.min_length_to_drop = min_length_to_drop
        self.min_size = min_size
        self.fps = fps
        self.raw_fps = raw_fps
        self.view_map = view_map
        self.dataset_name = dataset_name
        self.max_chunk = max_chunk
        self.copy_videos = copy_videos
        assert fps <= self.raw_fps, f"requested to train at {fps} fps but in {self.dataset_name} videos are {self.raw_fps} fps."

        self.min_fps = min_fps
        self.transform = transform
        self.read_intermediate_frames = read_intermediate_frames
        self.h5_reader = None
        self.debug_log = debug_log
        self.cameras = cameras # cameras is the list of regex'

        csv_file = os.path.join(self.cw_path, 'dataset_index.csv')
        samples = pd.read_csv(csv_file)

        if filter_samples_func_kwargs is None:
            filter_samples_func_kwargs = {}

        self.samples = samples
        self.indices = np.arange(len(self.samples))
        self.total_indices = len(self.indices)
        self.level_2 = level_2
        self.level_2_v2 = level_2_v2
        self.max_window_s = max_window_s
        self.max_fps = max_fps
        self.l2_chunked_actions = l2_chunked_actions

    def filter_samples(self, samples):
        return samples


    def __getitem__(self, index):
        if self.min_size is not None:
            index = index % len(self.indices)
        log_func = logger.info if self.debug_log else logger.debug
        index_ = index
        index = self.indices[index]
        # index = 58533
        path = self.samples.iloc[index]
        winfo = torch.utils.data.get_worker_info()
        wid = winfo.id if winfo is not None else 0

        log_func(f"[worker id {wid}, index {index}]reading element {path.path}")
        trajectory_id = path.path[5:].replace('/', '.')
        lock = FileLock(f'/tmp/{trajectory_id[-200:]:}.lock') # the slice is to avoid too long filenames
        log_func(f'[worker id {wid}, index {index}]acquiring lock file: /tmp/{trajectory_id}.lock')
        with lock:
            ret = self.load_element_l2(path, index)
            log_func(f'[worker id {wid}, index {index}]releasing lock file: /tmp/{trajectory_id}.lock')
        log_func(f"[worker id {wid}, index {index}]finished reading element {path.path}")

        return *ret, index

    def pad_chunked_actions(self, arrays, pad_value=0.0):
        """
        Pads a list of numpy arrays of shape (N, 7) to the max N among them and
        returns (padded, pad_mask).

        PyTorch Transformer convention:
        pad_mask: bool array of shape (B, S) where True marks padding positions
                    to be ignored by attention.

        Parameters:
            arrays (list of np.ndarray): Each array has shape (N, 7), N may vary.
            pad_value (float): Value to pad with (default=0.0).

        Returns:
            padded: np.ndarray of shape (len(arrays), max_N, 7)
            pad_mask: np.ndarray of shape (len(arrays), max_N), dtype=bool
                    True => masked (padding), False => valid token
        """
        if len(arrays) == 0:
            return np.empty((0, 0, 7), dtype=np.float32), np.empty((0, 0), dtype=bool)

        B = len(arrays)
        max_N = max(arr.shape[0] for arr in arrays)

        padded = np.full((B, max_N, 7), pad_value, dtype=np.float32)
        pad_mask = np.ones((B, max_N), dtype=bool)  # True = ignore (padding)

        for i, arr in enumerate(arrays):
            n = arr.shape[0]
            padded[i, :n] = arr
            pad_mask[i, :n] = False  # valid tokens

        return padded, pad_mask

    def poses_to_diffs(self, poses):
        xyz = poses[:, :3]  # shape [T, 3]
        thetas = poses[:, 3:6]  # euler angles, shape [T, 3]
        matrices = [Rotation.from_euler("xyz", theta, degrees=False).as_matrix() for theta in thetas]
        xyz_diff = xyz[1:] - xyz[:-1]
        angle_diff = [matrices[t + 1] @ matrices[t].T for t in range(len(matrices) - 1)]
        angle_diff = [Rotation.from_matrix(mat).as_euler("xyz", degrees=False) for mat in angle_diff]
        angle_diff = np.stack([d for d in angle_diff], axis=0)
        closedness = poses[:, -1:]
        closedness_delta = closedness[1:] - closedness[:-1]
        return np.concatenate([xyz_diff, angle_diff, closedness_delta], axis=1)


    def load_element_l2(self, path, index):
        log_func = logger.info if self.debug_log else logger.debug
        winfo = torch.utils.data.get_worker_info()
        wid = winfo.id if winfo is not None else 0

        # -- load trajectory info
        tpath = 'data.h5'
        view_name = 'right'
        vpath = '24400334.mp4'

        log_func(f"[worker id {wid}, index {index}]open file for h5")
        # with opener(tpath, 'rb') as f:

        with h5py.File(tpath, "r") as f:
            trajectory = f['trajectory']
            cartesian_pos = np.array(trajectory["observation"]['robot_state']["cartesian_position"])
            gripper_pos = np.array(trajectory["observation"]['robot_state']["gripper_position"])
            if len(gripper_pos.shape) == 1:
                gripper_pos = gripper_pos[:, None]
            states = np.concatenate([cartesian_pos, gripper_pos], axis=1)  # [T, 7]
            buffers = []
            prenorm_buffers = []
            view_names = []
            extrinsics_buffers = []
            start_frame, end_frame, end_frame_state, indices, state_indices  = None, None, None, None, None
            
            log_func(f"[worker id {wid}, index {index}]open video file")

            f = open(vpath, "rb")

            with f as video_file:
                log_func(f"[worker id {wid}, index {index}]create video FD")
                vr = VideoReader(video_file, num_threads=-1, ctx=cpu(0))
                log_func(f"[worker id {wid}, index {index}]finish create video FD")
                # --
                vfps = vr.get_avg_fps()
                if vfps < (self.raw_fps // 2):
                    raise ValueError(f'in {self.dataset_name} fps should be {self.raw_fps}! Found a video with {vfps} FPS. path={vpath}')
                fpc = self.frames_per_clip
                vlen = len(vr)
                duration_sec = vlen / vfps

                l1_fps_range = list(range(self.min_fps, self.max_fps + 1))
                l1_fps_range = [x for x in l1_fps_range if x <= vfps]
                l1_fps = random.choice(l1_fps_range)

                min_duration = fpc / l1_fps
                if duration_sec < min_duration:
                    raise ValueError(f"Video is too short vpath={vpath}, min_duration={min_duration}, vid_duration={duration_sec}")

                # sample a subchunk of time from min_duration to self.max_window_s
                min_frames = min_duration * vfps
                max_frames = min(self.max_window_s * vfps, vlen)
                length = np.random.randint(min_frames, max_frames + 1)
                start = np.random.randint(0, vlen - length + 1)
                indices = np.arange(start, start+length, int(vfps / l1_fps))
                states = states[indices, :]
                actions = self.poses_to_diffs(states)

                if 'camera_extrinsics' in trajectory["observation"]:
                    extrinsics = np.array(trajectory["observation"]["camera_extrinsics"][view_name])
                    extrinsics = extrinsics[indices, :]
                else:
                    extrinsics = np.full((len(indices), 6), fill_value=np.nan)
                log_func(f"[worker id {wid}, index {index}]start reading frames")
                vr.seek(0)  # go to start of video before sampling frames
                buffer = vr.get_batch(indices).asnumpy()
                log_func(f"[worker id {wid}, index {index}]finish reading frames")

                # we only implement the window_dynamic variant
                n_l1_frames = buffer.shape[0]
                n_midpoints = self.frames_per_clip - 2
                l2_idxs =random.sample(range(1, n_l1_frames-1), n_midpoints)
                l2_idxs = sorted(l2_idxs)
                l2_idxs = [0] + l2_idxs + [n_l1_frames - 1]

                chunked_action_idxs = [list(range(l2_idxs[i], l2_idxs[i+1])) for i in range(len(l2_idxs)-1)]
                chunked_actions = [actions[idxs] for idxs in chunked_action_idxs]

                chunked_actions, chunked_actions_mask = self.pad_chunked_actions(chunked_actions) # (l2_t, l1_t, 7)
                # repeat last action to make it same length as obs
                last_row = chunked_actions[-1][np.newaxis, ...]
                chunked_actions = np.concatenate([chunked_actions, last_row], axis=0)
                chunked_actions_mask = np.concatenate(
                    [chunked_actions_mask, np.ones((1, chunked_actions_mask.shape[1]), dtype=bool)],
                    axis=0
                )  # -> shape (T+1, M)

                actions = self.poses_to_diffs(states)
                # repeat last action to make it same length as obs
                last_action = actions[-1:].copy()
                actions = np.concatenate([actions, last_action], axis=0) # (17, 7)
                states = states[l2_idxs]
                actions = actions[l2_idxs]

                extrinsics = extrinsics[l2_idxs]
                buffer = buffer[l2_idxs]

                # wrong logic. just for testing
                buffer = self.transform(buffer)
                prenorm_buffer = buffer

                buffers.append(buffer)
                prenorm_buffers.append(prenorm_buffer)
                extrinsics_buffers.append(extrinsics)
                view_names.append(view_name)

            buffer = torch.stack(buffers, dim=1)
            prenorm_buffer = torch.stack(prenorm_buffers, dim=1)
            padding_mask = torch.ones(self.frames_per_clip, dtype=torch.float32)
            actions = torch.from_numpy(actions).float()
            chunked_actions = torch.from_numpy(chunked_actions).float() if chunked_actions is not None else torch.empty(0)
            chunked_actions_mask = torch.as_tensor(chunked_actions_mask, dtype=torch.bool) if chunked_actions is not None else torch.empty(0)
            states = torch.from_numpy(states).float()
            extrinsics = torch.from_numpy(extrinsics).float()
            view_names = np.array(view_names)

            prenorm_buffer = einops.rearrange(prenorm_buffer, 'c v t h w -> t v h w c')

        if self.l2_chunked_actions:
            actions = chunked_actions
            actions_mask = chunked_actions_mask

            if actions.shape[1] > self.max_chunk:
                raise ValueError(f"Action sequence length {actions.shape[1]} exceeds max chunk size {self.max_chunk}")
        else:
            actions_mask = torch.empty(0)

        start_frame = 0

        view_ids = torch.from_numpy(np.array([self.view_map[v] for v in view_names]))
        return (
            buffer, # [3, V, T, H, W]
            prenorm_buffer, # [T, V, H, W, 3]
            actions, # [T, t, 7]
            actions_mask, # [T, t]
            states, # [T, 7]
            extrinsics, # [T, V, 6]
            padding_mask, # [T]
            view_ids, # list of strs
            start_frame, # []
            path.path,
        )
    


    def __len__(self):
        if self.min_size is not None:
            return max(len(self.indices), self.min_size)
        return len(self.indices)
