import datetime
import os
import random

import numpy as np
import torch


def set_seed(seed):
    """Seed the CPU and available PyTorch accelerators, Python and NumPy."""
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:2")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)


def get_now_time():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def debug_print(text, fuc_name=""):
    print(f"{get_now_time()} - {fuc_name} - said: {text}")
