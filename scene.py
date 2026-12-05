"""RGB-only scene contract and iTACO/3dlg adapter.

The inference reader receives only the extracted RGB directory. It cannot load
the neighbouring iTACO depth, segment, actor pose or GT surface files.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from kg_sam3d.data.video2articulation import index
from kg_sam3d.rgb_pipeline import preprocess_rgb
from kg_sam3d.perception.rgb_video import estimate_camera_step


@dataclass
class Scene:
    rgb: np.ndarray
    depth: np.ndarray
    object_mask: np.ndarray
    K: np.ndarray
    T_world_cam: np.ndarray
    frame_ids: np.ndarray

    def validate(self) -> None:
        t, h, w, c = self.rgb.shape
        if c != 3 or self.rgb.dtype != np.uint8:
            raise ValueError("scene RGB must be uint8 [T,H,W,3]")
        if self.depth.shape != (t, h, w) or self.object_mask.shape != (t, h, w):
            raise ValueError("scene depth and mask shapes must match RGB")
        if self.K.shape not in ((3, 3), (t, 3, 3)):
            raise ValueError("scene intrinsics must be [3,3] or [T,3,3]")
        if self.T_world_cam.shape != (t, 4, 4) or self.frame_ids.shape != (t,):
            raise ValueError("scene camera poses and frame IDs have wrong shape")
        if not np.isfinite(self.T_world_cam).all():
            raise ValueError("estimated camera poses failed; cannot infer motion")
        if not np.isfinite(self.depth).all() or np.any(self.depth <= 0):
            raise ValueError("estimated depth has nonpositive or nonfinite values")

    def save(self, path: str | Path) -> None:
        self.validate()
        np.savez_compressed(path, rgb=self.rgb, depth=self.depth,
                            object_mask=self.object_mask.astype(bool), K=self.K,
                            T_world_cam=self.T_world_cam, frame_ids=self.frame_ids)

    @classmethod
    def load(cls, path: str | Path) -> "Scene":
        with np.load(path, allow_pickle=False) as data:
            scene = cls(*(data[name] for name in
                          ("rgb", "depth", "object_mask", "K", "T_world_cam", "frame_ids")))
        scene.validate()
        return scene


def find_3dlg_view(root: str | Path, sample_id: str) -> Path:
    matches = [s for group in index(root).values() for s in group if s.sample_id == sample_id]
    if len(matches) != 1:
        raise ValueError(f"expected one 3dlg sample in split manifest: {sample_id}")
    path = matches[0].path / "rgb"
    if not path.is_dir():
        raise FileNotFoundError(f"RGB frames missing: {path}")
    return path


def prepare_rgb_scene(root: str | Path, sample_id: str, output: str | Path,
                      *, max_frames: int = 24, seed: int = 42,
                      resume: bool = False) -> Path:
    output = Path(output)
    scene_path = output / "scene.npz"
    if resume and scene_path.is_file():
        previous = Scene.load(scene_path)
        manifest_path = output / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
        if (manifest.get("sample_id") == sample_id and manifest.get("seed") == seed
                and manifest.get("requested_max_frames", len(previous.rgb)) == max_frames):
            return scene_path
    rgb_dir = find_3dlg_view(root, sample_id)
    cache = preprocess_rgb(rgb_dir, output / "perception", config={
        "perception": {"max_frames": max_frames, "device": "cpu", "disable_xformers": True,
                       "depth_input_size": 252,
                       "mask_selection": "largest_plausible_v1",
                       "camera_max_reprojection_px": 5.0}}, seed=seed, resume=resume)
    with np.load(cache, allow_pickle=False) as data:
        scene = Scene(*(data[name] for name in
                        ("rgb", "depth", "object_mask", "K", "T_world_cam", "frame_ids")))
    output.mkdir(parents=True, exist_ok=True)
    scene.save(scene_path)
    manifest = {"sample_id": sample_id, "protocol": "rgb_only", "seed": seed,
                "requested_max_frames": max_frames,
                "frame_ids": scene.frame_ids.tolist(),
                "camera_convention": "x-right,y-down,z-forward; T_world_cam maps camera to world",
                "units": "estimated metres; absolute scale not independently verified",
                "sources": {"rgb": "3dlg RGB frames", "depth": "Depth Anything V2 metric Hypersim small, PyTorch attention CPU",
                            "object_mask": "SAM 2.1 tiny, depth-box prompt",
                            "K": "assumed focal 0.9*max(H,W)",
                            "T_world_cam": "background LK/PnP estimated"},
                "stages": {"prepare": "complete", "motion": "pending", "generation": "pending"}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return scene_path


def prepare_sam31_scene(source_run: str | Path, mask_file: str | Path,
                        output: str | Path, *, seed: int = 42) -> Path:
    """Create a separate scene using SAM 3.1 masks and refit RGB-only cameras."""
    source_run, mask_file, output = Path(source_run), Path(mask_file), Path(output)
    if source_run.resolve() == output.resolve():
        raise ValueError("SAM 3.1 trial needs a separate output directory")
    source = Scene.load(source_run / "scene.npz")
    with np.load(mask_file, allow_pickle=False) as data:
        masks = data["masks"].astype(bool)
        frame_ids = data["frame_ids"]
    if masks.shape != source.object_mask.shape or not np.array_equal(frame_ids, source.frame_ids):
        raise ValueError("SAM 3.1 masks and source scene have different frame IDs or shapes")
    if np.count_nonzero(masks.sum((1, 2)) < 100) > 0:
        raise ValueError("SAM 3.1 produced an empty object mask in at least one frame")
    K = source.K if source.K.ndim == 2 else source.K[0]
    poses = np.repeat(np.eye(4)[None], len(source.rgb), axis=0)
    camera_stats = []
    for t in range(1, len(source.rgb)):
        step, quality = estimate_camera_step(
            source.rgb[t - 1], source.rgb[t], source.depth[t - 1],
            masks[t - 1], masks[t], K, max_median_reprojection_px=5.0)
        poses[t] = poses[t - 1] @ np.linalg.inv(step)
        camera_stats.append(quality)
    scene = Scene(source.rgb, source.depth, masks, source.K, poses, source.frame_ids)
    output.mkdir(parents=True, exist_ok=True)
    scene_path = output / "scene.npz"
    scene.save(scene_path)
    old = json.loads((source_run / "manifest.json").read_text())
    sam31 = json.loads((mask_file.parent / "manifest.json").read_text())
    manifest = {"sample_id": old["sample_id"], "protocol": "rgb_only",
                "seed": seed, "requested_max_frames": len(scene.rgb),
                "frame_ids": scene.frame_ids.tolist(),
                "sources": {**old["sources"],
                            "object_mask": "frozen SAM 3.1 video, text prompt",
                            "T_world_cam": "background LK/PnP refit with SAM 3.1 masks"},
                "sam31": {"prompt": sam31["prompt"],
                          "source_commit": sam31["source_commit"],
                          "checkpoint_revision": sam31["checkpoint_revision"],
                          "checkpoint_sha256": sam31["checkpoint_sha256"],
                          "mask_file": str(mask_file.resolve())},
                "camera_steps": camera_stats,
                "stages": {"prepare": "complete", "motion": "pending",
                           "generation": "pending"}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return scene_path
