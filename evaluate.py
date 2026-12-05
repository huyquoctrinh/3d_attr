"""Evaluator-only GT access for the completed OF-3DAT asset."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from kg_sam3d.data.video2articulation import index, load_eval_surface, load_oracle
from kg_sam3d.evaluation.geometry import sample_mesh, surface_metrics
from kg_sam3d.motion.joint_fit import fit_joint_from_poses
from kg_sam3d.motion.kinematics import invert_transform, transform_points
from kg_sam3d.reconstruction.similarity import fit_similarity_to_evidence
from .motion import MotionResult
from .pipeline import load_motion, sample_output


def joint_axis_in_world(base_pose: np.ndarray, axis_base: np.ndarray) -> np.ndarray:
    """Convert the joint fitter's base-frame direction into world coordinates."""
    result = np.asarray(base_pose, float)[:3, :3] @ np.asarray(axis_base, float)
    return result / np.linalg.norm(result)


def _input_diagnostics(scene, motion, oracle: dict) -> dict:
    """Evaluator-only diagnostics; these values never alter inference."""
    mask_iou, mask_precision, mask_recall = [], [], []
    depth_ratio, camera_rotation, camera_translation = [], [], []
    for t in range(len(scene.rgb)):
        predicted = motion.masks[t, 1]
        gt = oracle["segment"][t] == oracle["actor_ids"]["moving"]
        intersection = np.count_nonzero(predicted & gt)
        mask_iou.append(float(intersection / max(np.count_nonzero(predicted | gt), 1)))
        mask_precision.append(float(intersection / max(np.count_nonzero(predicted), 1)))
        mask_recall.append(float(intersection / max(np.count_nonzero(gt), 1)))
        valid = (scene.object_mask[t] & np.isfinite(oracle["depth"][t])
                 & (oracle["depth"][t] > .05))
        depth_ratio.append(float(np.median(scene.depth[t][valid] / oracle["depth"][t][valid])))
        estimated = invert_transform(scene.T_world_cam[0]) @ scene.T_world_cam[t]
        true = invert_transform(oracle["T_world_cam"][0]) @ oracle["T_world_cam"][t]
        camera_rotation.append(float(np.degrees(Rotation.from_matrix(
            estimated[:3, :3] @ true[:3, :3].T).magnitude())))
        camera_translation.append(float(np.linalg.norm(estimated[:3, 3] - true[:3, 3])))
    return {"moving_mask_iou_by_frame": mask_iou,
            "median_moving_mask_iou": float(np.median(mask_iou)),
            "median_moving_mask_precision": float(np.median(mask_precision)),
            "median_moving_mask_recall": float(np.median(mask_recall)),
            "median_estimated_to_gt_depth_ratio": float(np.median(depth_ratio)),
            "median_camera_rotation_error_degrees": float(np.median(camera_rotation)),
            "last_camera_translation_error_m": camera_translation[-1],
            "assumed_focal_px": float((scene.K[0] if scene.K.ndim == 3 else scene.K)[0, 0]),
            "gt_focal_px": float(oracle["K"][0, 0]),
            "source": "evaluator-only 3dlg GT; not used for inference"}


def _split_support_diagnostics(output: Path) -> dict:
    with np.load(output / "condition/condition.npz", allow_pickle=False) as data:
        points, labels = data["points_model"], data["labels"]
    if not (output / "whole_aligned_normalized.glb").is_file():
        if (output / "parts/base/reference_world.glb").is_file():
            from .evidence import Condition
            condition = Condition.load(output / "condition/condition.npz")
            observed = {}
            for part, name in enumerate(("base", "moving")):
                mesh = trimesh.load(output / f"parts/{name}/reference_world.glb", force="mesh")
                T_model_world = invert_transform(condition.T_world_model)
                centers = transform_points(T_model_world, mesh.triangles_center)
                distances = cKDTree(points[labels == part]).query(centers)[0]
                observed[name] = {
                    "faces_farther_than_0_1_normalized_units_from_own_evidence_fraction":
                    float(np.mean(distances > .1)),
                    "median_distance_to_own_evidence_normalized_units": float(np.median(distances))}
            return {"method": "separately generated links", "per_link": observed,
                    "source": "estimated evidence and generated meshes; no GT"}
        raise FileNotFoundError(f"no whole or separate mesh diagnostic in {output}")
    mesh = trimesh.load(output / "whole_aligned_normalized.glb", force="mesh")
    faces = mesh.triangles_center
    base_distance = cKDTree(points[labels == 0]).query(faces)[0]
    moving_distance = cKDTree(points[labels == 1]).query(faces)[0]
    return {"faces_farther_than_0_1_normalized_units_from_evidence_fraction":
            float(np.mean(np.minimum(base_distance, moving_distance) > .1)),
            "faces_with_label_distance_margin_under_0_02_fraction":
            float(np.mean(np.abs(base_distance - moving_distance) < .02)),
            "source": "estimated evidence and generated mesh; no GT"}


def evaluate_run(sample_id: str, *, dataset_root: str | Path = "dataset/3dlg",
                 output_root: str | Path = "outputs/of_3dat", seed: int = 42) -> dict:
    """Use one whole-object GT alignment; never align links independently."""
    output = sample_output(output_root, sample_id)
    if not (output / "asset/links/base.glb").is_file():
        raise FileNotFoundError(f"completed OF-3DAT asset missing: {output}")
    samples = [s for group in index(dataset_root).values() for s in group if s.sample_id == sample_id]
    if len(samples) != 1:
        raise ValueError(f"sample not found in 3dlg split: {sample_id}")
    sample = samples[0]
    # This is deliberately in the evaluator module, never imported by scene,
    # motion, evidence, Omni, reconstruction, or the inference pipeline.
    from .scene import Scene
    scene = Scene.load(output / "scene.npz")
    oracle = load_oracle(sample, frame_ids=scene.frame_ids.astype(int).tolist(), point_stride=32)
    motion: MotionResult = load_motion(output)
    predicted = {}
    for part, name in enumerate(("base", "moving")):
        mesh = trimesh.load(output / f"asset/links/{name}.glb", force="mesh")
        points = sample_mesh(mesh, 10_000, seed=seed)
        predicted[name] = transform_points(motion.T_world_part[0, part], points)
    gt = {
        "base": load_eval_surface(sample, oracle["base_actor_ids"], seed=seed),
        "moving": load_eval_surface(sample, oracle["actor_ids"]["moving"], seed=seed),
    }
    whole_pred = np.concatenate(list(predicted.values()))
    whole_gt = np.concatenate(list(gt.values()))
    fit = fit_similarity_to_evidence(whole_pred, whole_gt, seed=seed,
                                     max_points=3000)
    alignment = np.asarray(fit["T_part_generator"])
    results = {}
    for name in ("base", "moving"):
        aligned = transform_points(alignment, predicted[name])
        results[name] = surface_metrics(aligned, gt[name], threshold_m=.02)
    results["whole"] = surface_metrics(transform_points(alignment, whole_pred),
                                        whole_gt, threshold_m=.02)
    gt_joint, _ = fit_joint_from_poses(oracle["T_world_part"]["base"],
                                       oracle["T_world_part"]["moving"])
    # Compare directions through the reference camera. The geometry-based
    # object alignment can rotate a symmetric cabinet arbitrarily, which would
    # contaminate a joint-direction score.
    R_gt_world_est_world = (oracle["T_world_cam"][0, :3, :3]
                            @ scene.T_world_cam[0, :3, :3].T)
    axis_pred = R_gt_world_est_world @ np.asarray(motion.joint.axis, float)
    axis_pred /= np.linalg.norm(axis_pred)
    # fit_joint_from_poses reports its axis in the reference *base* frame.
    # Convert through that base pose before comparing in the GT camera frame.
    axis_gt = joint_axis_in_world(oracle["T_world_part"]["base"][0], gt_joint.axis)
    axis_error = float(np.degrees(np.arccos(np.clip(abs(axis_pred @ axis_gt), 0, 1))))
    state_pred = np.asarray(motion.joint.states, float)
    state_gt = np.asarray(gt_joint.states, float)
    if motion.joint.kind == gt_joint.kind:
        metric_scale = float(np.linalg.norm(alignment[:3, 0])) if gt_joint.kind == "prismatic" else 1.0
        pred_delta = (state_pred - state_pred[0]) * metric_scale
        gt_delta = state_gt - state_gt[0]
        state_error = float(min(np.sqrt(np.mean((pred_delta - gt_delta) ** 2)),
                                np.sqrt(np.mean((pred_delta + gt_delta) ** 2))))
    else:
        state_error = None
    joint_metrics = {"gt_type": gt_joint.kind,
                     "type_correct": bool(motion.joint.kind == gt_joint.kind),
                     "axis_error_degrees_sign_invariant": axis_error,
                     "state_rmse_after_reference_zero": state_error,
                     "state_rmse_unit": "m" if gt_joint.kind == "prismatic" else "rad"}
    report = {"sample_id": sample_id, "protocol": "RGB-only inference; evaluator-only held-out view_init GT",
              "alignment": "one object-level similarity shared by all links",
              "T_gt_estimated_world": alignment.tolist(),
              "metrics": results, "joint_inference": motion.joint.to_json(),
              "joint_metrics": joint_metrics,
              "input_diagnostics": _input_diagnostics(scene, motion, oracle),
              "split_support_diagnostics": _split_support_diagnostics(output),
              "metric_scale_caveat": "estimated monocular depth scale; object-level evaluation alignment applied"}
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
