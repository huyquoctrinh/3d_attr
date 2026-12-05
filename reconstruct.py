"""Metric placement and an explicit geometric part-split fallback."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from kg_sam3d.motion.kinematics import transform_points, invert_transform
from kg_sam3d.reconstruction.export import export_asset
from kg_sam3d.schemas import Manifest
from .evidence import Condition
from .motion import MotionResult
from .scene import Scene


def export_full_object_mesh(output: str | Path) -> dict:
    """Place the unsplit generated mesh in the estimated reference world frame."""
    output = Path(output)
    source = output / "whole_aligned_normalized.glb"
    condition_path = output / "condition/condition.npz"
    if not source.is_file() or not condition_path.is_file():
        raise FileNotFoundError("aligned whole mesh or condition missing; run inference through export")
    mesh = trimesh.load(source, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
        raise ValueError(f"invalid aligned whole mesh: {source}")
    condition = Condition.load(condition_path)
    mesh.apply_transform(condition.T_world_model)
    destination = output / "asset"
    destination.mkdir(parents=True, exist_ok=True)
    mesh.export(destination / "full_object_reference.glb")
    mesh.export(destination / "full_object_reference.ply")
    summary = {"glb": str((destination / "full_object_reference.glb").resolve()),
               "ply": str((destination / "full_object_reference.ply").resolve()),
               "vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
               "frame": "estimated world, chosen reference articulation state",
               "units": "estimated metres; absolute scale unverified",
               "articulated": False,
               "source": "frozen Hunyuan3D-Omni whole mesh, aligned to estimated evidence"}
    (destination / "full_object_reference.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def align_whole_mesh(mesh: trimesh.Trimesh, evidence_model: np.ndarray,
                     *, seed: int = 42) -> tuple[trimesh.Trimesh, dict]:
    """Bounded similarity in Omni normalized coordinates using inference points."""
    rng = np.random.default_rng(seed)
    source, _ = trimesh.sample.sample_surface(mesh, 4000, seed=seed)
    target = np.asarray(evidence_model, np.float64)
    if len(target) > 4000:
        target = target[rng.choice(len(target), 4000, replace=False)]
    if len(source) < 100 or len(target) < 100:
        raise ValueError("alignment needs at least 100 mesh and evidence points")
    target_tree = cKDTree(target)

    def objective(p):
        R = Rotation.from_rotvec(p[:3]).as_matrix()
        x = np.exp(p[6]) * (source @ R.T) + p[3:6]
        seen = cKDTree(x).query(target, workers=-1)[0]
        # A small reverse term discourages fitting a tiny generated fragment.
        generated = target_tree.query(x, workers=-1)[0]
        return (np.mean(np.minimum(seen, .15) ** 2)
                + .15 * np.mean(np.minimum(generated, .20) ** 2)
                + .002 * float(p[:3] @ p[:3])
                + .002 * float(p[6] ** 2))

    initial = objective(np.zeros(7))
    bounds = [(-.35, .35)] * 3 + [(-.2, .2)] * 3 + [(-.25, .25)]
    fit = minimize(objective, np.zeros(7), method="Powell", bounds=bounds,
                   options={"maxiter": 60, "ftol": 1e-5})
    accepted = bool(np.isfinite(fit.fun) and fit.fun < .9 * initial)
    p = fit.x if accepted else np.zeros(7)
    T = np.eye(4)
    T[:3, :3] = np.exp(p[6]) * Rotation.from_rotvec(p[:3]).as_matrix()
    T[:3, 3] = p[3:6]
    aligned = mesh.copy()
    aligned.apply_transform(T)
    return aligned, {"accepted": accepted, "T_model_generated": T.tolist(),
                     "objective_before": float(initial),
                     "objective_after_proposed": float(fit.fun),
                     "source": "estimated visible surface; no GT geometry",
                     "bounds": "rotation <= 0.35 rad/component, shift <= 0.2 model units, log-scale <= 0.25"}


def split_by_observed_parts(mesh: trimesh.Trimesh, condition: Condition) -> dict[str, trimesh.Trimesh]:
    """Assign generated faces to the nearest motion-labelled evidence.

    This is a deterministic fallback and is not X-Part. The resulting cut
    surfaces may be open; this is recorded in the export manifest.
    """
    faces = np.asarray(mesh.triangles_center)
    if len(faces) == 0:
        raise ValueError("generated mesh has no faces")
    distances = []
    for label in (0, 1):
        observed = condition.points_model[condition.labels == label]
        if len(observed) < 30:
            raise ValueError(f"too few observed points for link {label}")
        distances.append(cKDTree(observed).query(faces, workers=-1)[0])
    assignment = np.argmin(np.stack(distances, axis=1), axis=1).astype(np.uint8)
    adjacency = mesh.face_adjacency
    # Local majority smoothing suppresses single-face speckles while keeping
    # the observed part boundary close to the point-control evidence.
    for _ in range(3):
        vote = np.zeros((len(faces), 2), np.int32)
        np.add.at(vote, (adjacency[:, 0], assignment[adjacency[:, 1]]), 1)
        np.add.at(vote, (adjacency[:, 1], assignment[adjacency[:, 0]]), 1)
        high = np.max(vote, axis=1)
        change = high >= 3
        assignment[change] = np.argmax(vote[change], axis=1)
    result = {}
    for label, name in ((0, "base"), (1, "moving")):
        selected = np.flatnonzero(assignment == label)
        if len(selected) < 20:
            raise ValueError(f"geometric split assigned too few faces to {name}")
        part = mesh.submesh([selected], append=True, repair=False)
        if not isinstance(part, trimesh.Trimesh) or part.is_empty:
            raise ValueError(f"geometric split produced empty {name} mesh")
        result[name] = part
    return result


def export_reconstruction(scene: Scene, motion: MotionResult, condition: Condition,
                          mesh_path: str | Path, output: str | Path,
                          *, seed: int = 42) -> dict:
    raw = trimesh.load(mesh_path, force="mesh")
    if not isinstance(raw, trimesh.Trimesh) or raw.is_empty:
        raise ValueError(f"invalid Omni mesh: {mesh_path}")
    aligned, fit = align_whole_mesh(raw, condition.points_model, seed=seed)
    parts = split_by_observed_parts(aligned, condition)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    aligned.export(output / "whole_aligned_normalized.glb")
    ref = condition.reference_index
    # Split geometry is in the reference-state world frame after T_world_model.
    # Convert each link to its own first-frame canonical coordinates.
    canonical = {}
    for part_index, name in enumerate(("base", "moving")):
        mesh = parts[name].copy()
        T_part_world_ref = invert_transform(motion.T_world_part[ref, part_index])
        mesh.apply_transform(T_part_world_ref @ condition.T_world_model)
        canonical[name] = mesh
    run_manifest_path = output / "manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text()) if run_manifest_path.is_file() else {}
    input_sources = run_manifest.get("sources", {})
    sources = {"rgb": "3dlg RGB", "depth": "estimated Depth Anything V2",
               "masks": input_sources.get("object_mask", "estimated SAM 2.1") + " + residual flow",
               "camera": input_sources.get("T_world_cam", "estimated background PnP"),
               "part_poses": "estimated rigid tracks", "geometry": "frozen Hunyuan3D-Omni point control"}
    manifest = Manifest("of_3dat", "rgb_only", scene.frame_ids.astype(int).tolist(),
                        sources, units="estimated metres; scale not independently verified",
                        seed=seed, stage_status={"prepare": "complete", "motion": "complete",
                                                "generation": "complete", "split": "complete"})
    export_asset(output / "asset", canonical, motion.joint,
                 motion.T_world_part, manifest, urdf=True)
    full_object = export_full_object_mesh(output)
    summary = {"alignment": fit, "split_backend": "nearest motion-labelled evidence (fallback; not X-Part)",
               "parts": {name: {"faces": int(len(mesh.faces)),
                                "watertight": bool(mesh.is_watertight)}
                         for name, mesh in canonical.items()},
               "reference_frame_id": int(scene.frame_ids[ref]),
               "full_object": full_object,
               "joint": motion.joint.to_json(),
               "limits": "observed joint-state range only"}
    (output / "reconstruction.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
