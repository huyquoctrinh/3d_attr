"""Resumable OF-3DAT single-joint inference stages."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from kg_sam3d.schemas import Joint
from .evidence import Condition, make_condition
from .motion import MotionResult, discover_single_joint
from .scene import Scene, prepare_rgb_scene


STAGES = ("prepare", "motion", "condition", "generation", "export")


def sample_output(root: str | Path, sample_id: str) -> Path:
    return Path(root) / sample_id.replace("/", "__")


def _update_manifest(output: Path, stage: str, status: str, *, failure: str | None = None) -> None:
    path = output / "manifest.json"
    data = json.loads(path.read_text()) if path.is_file() else {}
    data.setdefault("stages", {})[stage] = status
    if failure:
        data["failure"] = {"stage": stage, "message": failure}
    else:
        data.pop("failure", None)
    path.write_text(json.dumps(data, indent=2) + "\n")


def save_motion(result: MotionResult, output: Path) -> None:
    np.savez_compressed(output / "motion.npz", masks=result.masks,
                        T_world_part=result.T_world_part)
    (output / "motion.json").write_text(json.dumps({
        "joint": result.joint.to_json(), "stats": result.stats}, indent=2) + "\n")


def load_motion(output: Path) -> MotionResult:
    info = json.loads((output / "motion.json").read_text())
    with np.load(output / "motion.npz", allow_pickle=False) as data:
        masks, poses = data["masks"], data["T_world_part"]
    joint = Joint(**info["joint"])
    return MotionResult(masks, poses, joint, info["stats"])


def run(sample_id: str, *, dataset_root: str | Path = "dataset/3dlg",
        output_root: str | Path = "outputs/of_3dat", max_frames: int = 24,
        seed: int = 42, steps: int = 12, resolution: int = 128,
        resume: bool = False, stop_after: str = "export", device: str = "cuda",
        flow_backend: str = "raft") -> Path:
    if stop_after not in STAGES:
        raise ValueError(f"unknown stage: {stop_after}")
    output = sample_output(output_root, sample_id)
    output.mkdir(parents=True, exist_ok=True)
    timings = {}

    def measure(stage: str, action):
        start = time.perf_counter()
        try:
            value = action()
        except Exception as exc:
            _update_manifest(output, stage, "failed", failure=f"{type(exc).__name__}: {exc}")
            raise
        timings[stage] = time.perf_counter() - start
        _update_manifest(output, stage, "complete")
        (output / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")
        return value

    scene_path = measure("prepare", lambda: prepare_rgb_scene(
        dataset_root, sample_id, output, max_frames=max_frames, seed=seed, resume=resume))
    if stop_after == "prepare":
        return output
    scene = Scene.load(scene_path)
    cached_motion = (resume and (output / "motion.npz").is_file()
                     and (output / "motion.json").is_file())
    if cached_motion:
        motion = load_motion(output)
        cached_motion = (len(motion.masks) == len(scene.rgb)
                         and (("RAFT" in motion.stats.get("flow_backend", ""))
                              == (flow_backend == "raft")))
    if not cached_motion:
        motion = measure("motion", lambda: discover_single_joint(
            scene, seed=seed, flow_backend=flow_backend, device=device))
        save_motion(motion, output)
    if stop_after == "motion":
        return output
    condition_path = output / "condition/condition.npz"
    if resume and cached_motion and condition_path.is_file():
        condition = Condition.load(condition_path)
    else:
        condition = measure("condition", lambda: make_condition(scene, motion, seed=seed))
        condition.save(output / "condition", scene)
    if stop_after == "condition":
        return output
    generation = output / "generation"
    mesh_path = generation / "whole_normalized.glb"
    if not (resume and mesh_path.is_file() and (generation / "generation.json").is_file()):
        def generate():
            from .omni import HunyuanOmniAdapter
            adapter = HunyuanOmniAdapter(device=device)
            return adapter.run(output / "condition/reference.png", condition.points_model,
                               generation, seed=seed, steps=steps,
                               octree_resolution=resolution)
        measure("generation", generate)
        del generate
        import gc
        gc.collect()
        if device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()
    if stop_after == "generation":
        return output
    if not (resume and (output / "reconstruction.json").is_file()
            and (output / "asset/links/moving.glb").is_file()):
        from .reconstruct import export_reconstruction
        measure("export", lambda: export_reconstruction(scene, motion, condition,
                                                        mesh_path, output, seed=seed))
    return output
