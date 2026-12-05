"""Motion-compensated evidence and Omni point-control coordinates."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image

from kg_sam3d.evidence.canonicalize import fuse_points
from kg_sam3d.motion.kinematics import invert_transform, transform_points, unproject
from .motion import MotionResult
from .scene import Scene


# OpenCV camera (right, down, forward) to a right-handed, image-facing model
# frame (right, up, backward). This is explicit so it can be revised after the
# measured T1 alignment test, rather than hidden inside ICP.
R_MODEL_CAM = np.diag([1., -1., -1.])


@dataclass
class Condition:
    points_model: np.ndarray
    labels: np.ndarray  # 0 base, 1 moving
    T_world_model: np.ndarray  # includes uniform scale
    reference_index: int
    frame_visibility: np.ndarray

    def save(self, output: str | Path, scene: Scene) -> None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output / "condition.npz", points_model=self.points_model,
                            labels=self.labels, T_world_model=self.T_world_model,
                            reference_index=self.reference_index,
                            frame_visibility=self.frame_visibility)
        ref = self.reference_index
        rgba = np.dstack((scene.rgb[ref], scene.object_mask[ref].astype(np.uint8) * 255))
        Image.fromarray(rgba).save(output / "reference.png")
        (output / "condition.json").write_text(json.dumps({
            "reference_frame_id": int(scene.frame_ids[ref]),
            "point_count": int(len(self.points_model)),
            "base_points": int((self.labels == 0).sum()),
            "moving_points": int((self.labels == 1).sum()),
            "coordinate_frame": "model x-right,y-up,z-backward; reference camera state",
            "normalization": "centered observed bounding box, maximum extent maps to 1.96",
            "T_world_model": self.T_world_model.tolist(),
            "source": "estimated depth, masks, cameras, and rigid link poses only"
        }, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "Condition":
        with np.load(path, allow_pickle=False) as data:
            return cls(data["points_model"], data["labels"],
                       data["T_world_model"], int(data["reference_index"]),
                       data["frame_visibility"])


def _subsample(points: np.ndarray, confidence: np.ndarray, frame_visibility: np.ndarray,
               count: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if len(points) <= count:
        return points, frame_visibility
    # Probability reflects repeated independent observations while a small
    # uniform term retains newly revealed surfaces seen in one frame only.
    weights = confidence / max(confidence.max(), 1e-8)
    weights = .5 * weights + .5
    weights /= weights.sum()
    ids = rng.choice(len(points), size=count, replace=False, p=weights)
    return points[ids], frame_visibility[ids]


def make_condition(scene: Scene, motion: MotionResult, *, seed: int = 42,
                   points_per_link: int = 1024, pixel_stride: int = 3,
                   voxel_size: float = .0075) -> Condition:
    scene.validate()
    if motion.masks.shape[:2] != (len(scene.rgb), 2):
        raise ValueError("motion masks must have [T,2,H,W]")
    ref = int(motion.stats["reference_index"])
    K = scene.K if scene.K.ndim == 2 else scene.K[ref]
    rng = np.random.default_rng(seed)
    parts, labels, visibility = [], [], []
    for part in (0, 1):
        frames, weights = [], []
        for t in range(len(scene.rgb)):
            mask = motion.masks[t, part, ::pixel_stride, ::pixel_stride]
            yy, xx = np.where(mask)
            uv = np.stack((xx * pixel_stride, yy * pixel_stride), axis=1)
            z = scene.depth[t, uv[:, 1], uv[:, 0]]
            good = np.isfinite(z) & (z > .05)
            uv, z = uv[good], z[good]
            cam = unproject(uv, z, K)
            world = transform_points(scene.T_world_cam[t], cam)
            frames.append(world)
            weights.append(np.ones(len(world), np.float32))
        if sum(map(len, frames)) < 100:
            raise ValueError(f"insufficient estimated surface evidence for link {part}")
        fused = fuse_points(frames, motion.T_world_part[:, part], weights,
                            voxel_size=voxel_size)
        # Link canonical -> world in the chosen reference state.
        world_ref = transform_points(motion.T_world_part[ref, part], fused["points"])
        chosen, seen = _subsample(world_ref, fused["confidence"],
                                  fused["frame_visibility"], points_per_link, rng)
        parts.append(chosen)
        labels.append(np.full(len(chosen), part, np.uint8))
        visibility.append(seen)
    points_world = np.concatenate(parts)
    label = np.concatenate(labels)
    frame_visibility = np.concatenate(visibility)
    T_cam_world = invert_transform(scene.T_world_cam[ref])
    points_cam = transform_points(T_cam_world, points_world)
    points_model_unscaled = points_cam @ R_MODEL_CAM.T
    low, high = points_model_unscaled.min(0), points_model_unscaled.max(0)
    center = (low + high) / 2
    extent = float(np.max(high - low))
    if extent < .03:
        raise ValueError("observed object extent is too small for Omni point control")
    scale = extent / 1.96
    points_model = (points_model_unscaled - center) / scale
    if np.max(np.abs(points_model)) > 1.001:
        raise AssertionError("Omni points left normalized cube")
    T_cam_model = np.eye(4)
    T_cam_model[:3, :3] = R_MODEL_CAM * scale
    T_cam_model[:3, 3] = R_MODEL_CAM @ center
    T_world_model = scene.T_world_cam[ref] @ T_cam_model
    return Condition(points_model.astype(np.float32), label, T_world_model,
                     ref, frame_visibility)
