"""Camera-compensated motion discovery for one moving rigid link."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from kg_sam3d.motion.joint_fit import fit_joint_from_poses
from kg_sam3d.motion.kinematics import project, transform_points, unproject, invert_transform
from kg_sam3d.motion.se3_fit import ransac_kabsch
from kg_sam3d.schemas import Joint
from .scene import Scene


def ego_flow(depth: np.ndarray, K: np.ndarray, T_world_cam0: np.ndarray,
             T_world_cam1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expected image flow of a world-static surface at measured depth."""
    h, w = depth.shape
    yy, xx = np.mgrid[:h, :w]
    uv = np.stack((xx, yy), -1).reshape(-1, 2)
    xyz0 = unproject(uv, depth.reshape(-1), K)
    xyz1 = transform_points(invert_transform(T_world_cam1) @ T_world_cam0, xyz0)
    uv1 = project(xyz1, K).reshape(h, w, 2)
    flow = uv1 - np.stack((xx, yy), -1)
    valid = np.isfinite(flow).all(-1) & np.isfinite(depth) & (depth > 0)
    valid &= (xyz1[:, 2].reshape(h, w) > 0)
    valid &= (uv1[..., 0] >= 0) & (uv1[..., 0] < w)
    valid &= (uv1[..., 1] >= 0) & (uv1[..., 1] < h)
    flow[~valid] = 0
    return flow.astype(np.float32), valid


def _dense_flow(rgb0: np.ndarray, rgb1: np.ndarray) -> np.ndarray:
    gray0 = cv2.cvtColor(rgb0, cv2.COLOR_RGB2GRAY)
    gray1 = cv2.cvtColor(rgb1, cv2.COLOR_RGB2GRAY)
    return cv2.calcOpticalFlowFarneback(gray0, gray1, None, .5, 4, 25, 5, 7, 1.5, 0).astype(np.float32)


def _sample(field: np.ndarray, uv: np.ndarray) -> np.ndarray:
    xy = np.asarray(uv, np.float32).reshape(-1, 2)
    # OpenCV limits both source and destination dimensions to SHRT_MAX. Dense
    # image grids commonly contain >32767 samples, so remap in short strips.
    chunks = []
    for start in range(0, len(xy), 8192):
        part = xy[start:start + 8192]
        value = cv2.remap(field, part[:, 0].reshape(-1, 1),
                          part[:, 1].reshape(-1, 1), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        chunks.append(value.reshape(len(part), *field.shape[2:]))
    return np.concatenate(chunks) if chunks else np.empty((0, *field.shape[2:]))


def checked_flow(rgb0: np.ndarray, rgb1: np.ndarray,
                 max_cycle_px: float = 1.5,
                 estimator=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    infer = _dense_flow if estimator is None else estimator.infer
    forward, backward = infer(rgb0, rgb1), infer(rgb1, rgb0)
    h, w = forward.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    uv = np.stack((xx, yy), -1).reshape(-1, 2)
    endpoint = uv + forward.reshape(-1, 2)
    back = _sample(backward, endpoint)
    cycle = np.linalg.norm(forward.reshape(-1, 2) + back, axis=1)
    good = np.isfinite(cycle) & (cycle < max_cycle_px)
    good &= (endpoint[:, 0] >= 0) & (endpoint[:, 0] < w)
    good &= (endpoint[:, 1] >= 0) & (endpoint[:, 1] < h)
    return forward, backward, good.reshape(h, w)


def residual_mask(observed_flow: np.ndarray, ego: np.ndarray, valid: np.ndarray,
                  object_mask: np.ndarray, *, min_pixels: int = 60) -> tuple[np.ndarray, dict]:
    magnitude = np.linalg.norm(observed_flow - ego, axis=-1)
    eligible = valid & object_mask.astype(bool) & np.isfinite(magnitude)
    background = valid & ~object_mask.astype(bool) & np.isfinite(magnitude)
    noise = np.median(magnitude[background]) if background.any() else 0.0
    mad = np.median(np.abs(magnitude[background] - noise)) if background.any() else 0.0
    threshold = max(2.0, float(noise + 4 * 1.4826 * mad))
    moving = (magnitude > threshold) & eligible
    moving = cv2.morphologyEx(moving.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((5, 5), np.uint8)).astype(bool) & eligible
    count, labels, stats, _ = cv2.connectedComponentsWithStats(moving.astype(np.uint8), 8)
    candidates = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= min_pixels]
    if candidates:
        largest = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        moving = labels == largest
    else:
        moving[:] = False
    return moving, {"threshold_px": threshold, "moving_pixels": int(moving.sum()),
                    "background_flow_median_px": float(noise)}


def _warp_mask(mask_source: np.ndarray, flow_target_to_source: np.ndarray) -> np.ndarray:
    h, w = mask_source.shape
    yy, xx = np.mgrid[:h, :w]
    source_x = (xx + flow_target_to_source[..., 0]).astype(np.float32)
    source_y = (yy + flow_target_to_source[..., 1]).astype(np.float32)
    return cv2.remap(mask_source.astype(np.uint8), source_x, source_y,
                     cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT).astype(bool)


@dataclass
class MotionResult:
    masks: np.ndarray  # [T,2,H,W], base then moving
    T_world_part: np.ndarray  # [T,2,4,4]
    joint: Joint
    stats: dict


def discover_single_joint(scene: Scene, *, seed: int = 42,
                          max_tracks: int = 1500, flow_backend: str = "raft",
                          device: str = "cuda") -> MotionResult:
    """Estimate link masks and motions from predicted tensors only.

    Uses dense flow as an explicit CPU fallback. No dataset segmentation or
    pose files are opened. Fails when a moving rigid group is not observable.
    """
    scene.validate()
    if flow_backend not in ("raft", "farneback"):
        raise ValueError("flow_backend must be raft or farneback")
    estimator = None
    if flow_backend == "raft":
        from .flow import RaftLargeFlow
        estimator = RaftLargeFlow(device=device)
    t_count, h, w = scene.depth.shape
    K = scene.K if scene.K.ndim == 2 else scene.K[0]
    flows, backs, pair_masks, pair_stats = [], [], [], []
    for t in range(t_count - 1):
        forward, backward, cycle = checked_flow(scene.rgb[t], scene.rgb[t + 1],
                                                estimator=estimator)
        ego, valid = ego_flow(scene.depth[t], K, scene.T_world_cam[t],
                              scene.T_world_cam[t + 1])
        mask, stats = residual_mask(forward, ego, cycle & valid,
                                    scene.object_mask[t])
        flows.append(forward)
        backs.append(backward)
        pair_masks.append(mask)
        pair_stats.append(stats)
    areas = np.asarray([m.sum() for m in pair_masks])
    raw_areas = areas.copy()
    nonzero = areas[areas >= 60]
    median_area = float(np.median(nonzero)) if len(nonzero) else 0.0
    if median_area < 500:
        raise ValueError("moving residual region is too small to distinguish a link")
    for t in range(1, len(pair_masks)):
        if areas[t] < .35 * median_area or areas[t] > 1.6 * median_area:
            repaired = _warp_mask(pair_masks[t - 1], backs[t - 1]) & scene.object_mask[t]
            if repaired.sum() >= .35 * median_area:
                pair_masks[t] = repaired
                pair_stats[t]["propagated_from_previous"] = True
                areas[t] = repaired.sum()
    if areas[0] < .35 * median_area and len(pair_masks) > 1:
        repaired = _warp_mask(pair_masks[1], flows[0]) & scene.object_mask[0]
        if repaired.sum() >= .35 * median_area:
            pair_masks[0] = repaired
            pair_stats[0]["propagated_from_next"] = True
            areas[0] = repaired.sum()
    plausible = (raw_areas >= .5 * median_area) & (raw_areas <= 1.6 * median_area)
    if not np.any(plausible):
        raise ValueError("no stable moving-region size across frames")
    # A one-frame mask that swallows the base can be the largest. Select a
    # high-coverage region close to the temporal median instead.
    scores = np.where(plausible, raw_areas, -1)
    ref = int(np.argmax(scores))
    del estimator
    if device.startswith("cuda") and flow_backend == "raft":
        import torch
        torch.cuda.empty_cache()
    reference_mask = pair_masks[ref]
    if reference_mask.sum() < 60:
        raise ValueError("no coherent moving residual-flow region; motion is unobservable")
    yy, xx = np.where(reference_mask)
    rng = np.random.default_rng(seed)
    choose = rng.choice(len(xx), min(max_tracks, len(xx)), replace=False)
    uv_ref = np.stack((xx[choose], yy[choose]), axis=1).astype(np.float32)
    tracks = np.full((t_count, len(uv_ref), 2), np.nan, np.float32)
    tracks[ref] = uv_ref
    for t in range(ref, t_count - 1):
        tracks[t + 1] = tracks[t] + _sample(flows[t], tracks[t])
    for t in range(ref - 1, -1, -1):
        tracks[t] = tracks[t + 1] + _sample(backs[t], tracks[t + 1])
    xyz = np.full((t_count, len(uv_ref), 3), np.nan)
    for t in range(t_count):
        uv = tracks[t]
        inside = np.isfinite(uv).all(1) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        depth = _sample(scene.depth[t], uv)
        inside &= np.isfinite(depth) & (depth > .05)
        xyz[t, inside] = transform_points(scene.T_world_cam[t],
                                          unproject(uv[inside], depth[inside], K))
    poses = np.repeat(np.eye(4)[None], t_count, axis=0)
    inlier_counts = []
    reprojection_px = []
    for t in range(t_count):
        good = np.isfinite(xyz[ref]).all(1) & np.isfinite(tracks[t]).all(1)
        if good.sum() < 12:
            raise ValueError(f"too few tracked moving points at frame {t}: {good.sum()}")
        if t != ref:
            # Reference depth is used once. PnP avoids injecting independent
            # depth prediction errors into every target correspondence.
            object_points = np.ascontiguousarray(xyz[ref, good], np.float32)
            image_points = np.ascontiguousarray(tracks[t, good], np.float32)
            solved, rvec, tvec, inliers = cv2.solvePnPRansac(
                object_points, image_points, K, None, iterationsCount=500,
                reprojectionError=4.0, confidence=.999,
                flags=cv2.SOLVEPNP_EPNP)
            if not solved or inliers is None or len(inliers) < 20:
                raise ValueError(f"moving-link PnP failed at frame {t}")
            R, _ = cv2.Rodrigues(rvec)
            T_cam_refworld = np.eye(4)
            T_cam_refworld[:3, :3] = R
            T_cam_refworld[:3, 3] = tvec[:, 0]
            poses[t] = scene.T_world_cam[t] @ T_cam_refworld
            predicted, _ = cv2.projectPoints(object_points[inliers[:, 0]],
                                              rvec, tvec, K, None)
            error = np.linalg.norm(predicted[:, 0] - image_points[inliers[:, 0]], axis=1)
            reprojection_px.append(float(np.median(error)))
            inlier_counts.append(int(len(inliers)))
        else:
            inlier_counts.append(int(good.sum()))
            reprojection_px.append(0.0)
    # Re-zero at the first selected frame while keeping the canonical geometry
    # in the reference frame used by the tracker.
    T_moving0 = poses[0].copy()
    fit_poses = poses @ np.linalg.inv(T_moving0)
    base_poses = np.repeat(np.eye(4)[None], t_count, axis=0)
    joint, joint_stats = fit_joint_from_poses(base_poses, fit_poses)
    masks = np.zeros((t_count, 2, h, w), bool)
    for t in range(t_count):
        moving = pair_masks[min(t, t_count - 2)]
        if t == t_count - 1:
            moving = _warp_mask(pair_masks[-1], backs[-1])
        masks[t, 1] = moving & scene.object_mask[t]
        masks[t, 0] = scene.object_mask[t] & ~masks[t, 1]
    if joint.kind == "uncertain":
        raise ValueError(f"joint motion is insufficient or ambiguous: {joint_stats}")
    selected_error = (joint_stats["revolute_residual"] if joint.kind == "revolute"
                      else joint_stats["prismatic_residual"])
    if selected_error > .08 or np.count_nonzero(masks[:, 1].sum((1, 2)) > 500) < max(3, t_count // 2):
        raise ValueError(f"moving-link motion quality gate failed: residual={selected_error:.3f}, "
                         f"visible_frames={np.count_nonzero(masks[:, 1].sum((1, 2)) > 500)}/{t_count}")
    T_world_part = np.stack((base_poses, fit_poses), axis=1)
    return MotionResult(masks, T_world_part, joint,
                        {"reference_index": ref, "reference_frame_id": int(scene.frame_ids[ref]),
                         "flow_backend": "torchvision RAFT Large C_T_SKHT_V2" if flow_backend == "raft"
                                         else "OpenCV Farneback fallback",
                         "track_backend": "flow-propagated depth tracks",
                         "pair_stats": pair_stats, "rigid_inliers": inlier_counts,
                         "moving_pnp_median_reprojection_px": reprojection_px,
                         "joint_fit": joint_stats})
