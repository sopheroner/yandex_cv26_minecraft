# Copyright (c) OpenMMLab. All rights reserved.
import copy
import os.path as osp
from typing import List, Union

from mmengine.fileio import get_local_path

from mmdet.registry import DATASETS
from .coco import CocoDataset


@DATASETS.register_module()
class CocoMinecraftDataset(CocoDataset):
    """Dataset for COCO."""

    METAINFO = {
        'classes':
            ('bee', 'chicken', 'cow', 'creeper', 'enderman', 'fox', 'frog', 'ghast', 'goat', 'llama',
             'pig', 'sheep', 'skeleton', 'spider', 'turtle', 'wolf', 'zombie'),
        'palette': [(84, 125, 129), (173, 200, 47), (130, 95, 32), (30, 26, 185), (40, 250, 207), (168, 20, 123), (214, 107, 27), (108, 40, 208), (118, 37, 44), (29, 180, 14), (212, 193, 247), (16, 243, 109), (111, 78, 197), (83, 229, 230), (66, 74, 45), (234, 138, 229), (178, 26, 147)]}
