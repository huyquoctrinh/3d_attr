"""Frozen official Hunyuan3D-Omni point-conditioned shape adapter."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import trimesh


SOURCE_COMMIT = "4d47c0cc2bd0c4281963a7314ab330a5af36bfa8"
CHECKPOINT_REVISION = "70e803bfb4e127d534049d8ab8c8cb511780d485"


class HunyuanOmniAdapter:
    def __init__(self, *, source: str | Path = "third_party/hunyuan3d-omni",
                 checkpoint: str | Path = "checkpoints/hunyuan3d-omni",
                 device: str = "cuda"):
        source, checkpoint = Path(source).resolve(), Path(checkpoint).resolve()
        for path in (source / "hy3dshape/pipelines/pipeline_generation_sit_omni.py",
                     checkpoint / "model/pytorch_model.bin",
                     checkpoint / "vae/pytorch_model.bin",
                     checkpoint / "cond_encoder/pytorch_model.bin"):
            if not path.is_file():
                raise FileNotFoundError(f"Hunyuan3D-Omni source/checkpoint missing: {path}")
        import torch
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for Hunyuan3D-Omni")
        sys.path.insert(0, str(source))
        from hy3dshape.pipelines import Hunyuan3DOmniSiTFlowMatchingPipeline
        self.torch = torch
        self.device = device
        start = time.perf_counter()
        self.pipeline = Hunyuan3DOmniSiTFlowMatchingPipeline.from_pretrained(
            str(checkpoint), device=device, dtype=torch.float16)
        self.load_seconds = time.perf_counter() - start
        for module in (self.pipeline.model, self.pipeline.vae, self.pipeline.cond_encoder):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def run(self, reference_png: str | Path, points_model: np.ndarray,
            output: str | Path, *, seed: int = 42, steps: int = 12,
            octree_resolution: int = 128) -> dict:
        image = Path(reference_png)
        if not image.is_file():
            raise FileNotFoundError(f"Omni reference image missing: {image}")
        points = np.asarray(points_model, np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 100:
            raise ValueError("Omni point control requires at least 100 [N,3] points")
        if not np.isfinite(points).all() or np.max(np.abs(points)) > 1.01:
            raise ValueError("Omni point control must lie in normalized [-1,1] cube")
        if steps < 1 or octree_resolution < 16:
            raise ValueError("invalid Omni sampling settings")
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        torch = self.torch
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        start = time.perf_counter()
        control = torch.from_numpy(points[None]).to(self.device, dtype=self.pipeline.dtype)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        with torch.inference_mode():
            result = self.pipeline(image=str(image), point=control,
                                   num_inference_steps=steps,
                                   octree_resolution=octree_resolution,
                                   mc_level=0, guidance_scale=4.5,
                                   generator=generator)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        mesh = result["shapes"][0][0]
        if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
            raise RuntimeError("Hunyuan3D-Omni returned an empty mesh")
        mesh.export(output / "whole_normalized.glb")
        mesh.export(output / "whole_normalized.ply")
        np.savez_compressed(output / "condition_points.npz", points_model=points)
        stats = {"model": "Hunyuan3D-Omni", "source_commit": SOURCE_COMMIT,
                 "checkpoint_revision": CHECKPOINT_REVISION, "seed": seed,
                 "steps": steps, "octree_resolution": octree_resolution,
                 "points": int(len(points)), "vertices": int(len(mesh.vertices)),
                 "faces": int(len(mesh.faces)),
                 "wall_seconds": time.perf_counter() - start,
                 "model_load_seconds": self.load_seconds,
                 "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated())
                 if self.device.startswith("cuda") else None,
                 "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved())
                 if self.device.startswith("cuda") else None,
                 "weights_frozen": True}
        (output / "generation.json").write_text(json.dumps(stats, indent=2) + "\n")
        return stats
