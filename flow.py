"""Frozen torchvision RAFT optical flow adapter with a pinned local weight."""
from __future__ import annotations

from pathlib import Path

import numpy as np


RAFT_SHA256 = "ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322"


class RaftLargeFlow:
    def __init__(self, checkpoint: str | Path =
                 "checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth",
                 device: str = "cuda"):
        import torch
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"frozen RAFT checkpoint missing: {checkpoint}")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable for RAFT flow")
        model = raft_large(weights=None)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model = model.to(device).eval()
        self.transform = Raft_Large_Weights.DEFAULT.transforms()
        self.torch = torch
        self.device = device

    def infer(self, rgb0: np.ndarray, rgb1: np.ndarray) -> np.ndarray:
        import torch.nn.functional as F
        if rgb0.shape != rgb1.shape or rgb0.ndim != 3 or rgb0.shape[2] != 3:
            raise ValueError("RAFT expects two equal-size RGB frames")
        torch = self.torch
        h, w = rgb0.shape[:2]
        a = torch.from_numpy(np.ascontiguousarray(rgb0)).permute(2, 0, 1)[None]
        b = torch.from_numpy(np.ascontiguousarray(rgb1)).permute(2, 0, 1)[None]
        a, b = self.transform(a, b)
        pad_h, pad_w = (-h) % 8, (-w) % 8
        if pad_h or pad_w:
            a = F.pad(a, (0, pad_w, 0, pad_h), mode="replicate")
            b = F.pad(b, (0, pad_w, 0, pad_h), mode="replicate")
        with torch.inference_mode():
            flow = self.model(a.to(self.device), b.to(self.device),
                              num_flow_updates=12)[-1]
        return flow[0, :, :h, :w].permute(1, 2, 0).cpu().numpy().astype(np.float32)
