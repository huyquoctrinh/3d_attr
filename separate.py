"""Generate the estimated base and moving masks as separate frozen Omni meshes."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import trimesh

from kg_sam3d.motion.kinematics import invert_transform
from kg_sam3d.motion.kinematics import transform_points
from kg_sam3d.reconstruction.export import export_asset
from kg_sam3d.schemas import Manifest
from .evidence import Condition
from .pipeline import load_motion, sample_output
from .reconstruct import align_whole_mesh
from .scene import Scene


def local_condition(points_global: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map one part's points into the Omni cube; return local-to-global."""
    points = np.asarray(points_global, np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 100:
        raise ValueError("each link needs at least 100 observed [N,3] points")
    if not np.isfinite(points).all():
        raise ValueError("link points contain nonfinite values")
    low, high = points.min(0), points.max(0)
    extent = float(np.max(high - low))
    if extent < .03:
        raise ValueError("link evidence is too small for separate Omni conditioning")
    center, scale = (low + high) / 2, extent / 1.96
    local = ((points - center) / scale).astype(np.float32)
    if np.max(np.abs(local)) > 1.001:
        raise AssertionError("normalized link points left Omni cube")
    T_global_local = np.eye(4)
    T_global_local[:3, :3] *= scale
    T_global_local[:3, 3] = center
    return local, T_global_local


def prepare_parts(source: str | Path, output: str | Path, *, seed: int = 42,
                  moving_reference: str = "max_state") -> dict:
    """Cache two isolated image+point conditions from one RGB-only run."""
    source, output = Path(source), Path(output)
    scene = Scene.load(source / "scene.npz")
    motion = load_motion(source)
    condition = Condition.load(source / "condition/condition.npz")
    if len(scene.rgb) != len(motion.masks) or condition.frame_visibility.shape[1] != len(scene.rgb):
        raise ValueError("scene, motion and evidence frame counts disagree")
    ref = condition.reference_index
    if int(motion.stats["reference_index"]) != ref:
        raise ValueError("motion and evidence reference frames disagree")
    if moving_reference not in ("shared", "max_state"):
        raise ValueError("moving_reference must be shared or max_state")
    moving_ref = ref
    if moving_reference == "max_state":
        states = np.asarray(motion.joint.states, float)
        areas = motion.masks[:, 1].sum((1, 2))
        reliable = areas >= .5 * np.median(areas)
        scores = np.where(reliable, np.abs(states - states[ref]), -np.inf)
        moving_ref = int(np.argmax(scores))
    output.mkdir(parents=True, exist_ok=True)
    for filename in ("scene.npz", "motion.npz", "motion.json"):
        shutil.copy2(source / filename, output / filename)
    (output / "condition").mkdir(exist_ok=True)
    shutil.copy2(source / "condition/condition.npz", output / "condition/condition.npz")
    result = {"source": str(source.resolve()), "reference_index": ref,
              "reference_frame_id": int(scene.frame_ids[ref]), "seed": seed,
              "moving_reference": moving_reference,
              "parts": {}, "protocol": "RGB-only estimated masks/depth/cameras/joint; no GT inference"}
    for part, name in enumerate(("base", "moving")):
        part_ref = ref if part == 0 else moving_ref
        mask = motion.masks[part_ref, part]
        if mask.sum() < 100 or np.any(mask & motion.masks[part_ref, 1 - part]):
            raise ValueError(f"reference {name} mask is empty or overlaps the other part")
        directory = output / "parts" / name
        directory.mkdir(parents=True, exist_ok=True)
        rgba = np.dstack((scene.rgb[part_ref], mask.astype(np.uint8) * 255))
        Image.fromarray(rgba).save(directory / "reference.png")
        points_global = condition.points_model[condition.labels == part]
        world_ref = transform_points(condition.T_world_model, points_global)
        world_part_state = transform_points(
            motion.T_world_part[part_ref, part] @ invert_transform(motion.T_world_part[ref, part]),
            world_ref)
        from .evidence import R_MODEL_CAM
        model_view = transform_points(invert_transform(scene.T_world_cam[part_ref]), world_part_state)
        model_view = model_view @ R_MODEL_CAM.T
        points_local, T_view_local = local_condition(model_view)
        T_cam_local = R_MODEL_CAM @ T_view_local[:3, :3]
        T_cam_local_4 = np.eye(4)
        T_cam_local_4[:3, :3] = T_cam_local
        T_cam_local_4[:3, 3] = R_MODEL_CAM @ T_view_local[:3, 3]
        T_world_local = scene.T_world_cam[part_ref] @ T_cam_local_4
        np.savez_compressed(directory / "condition.npz", points_local=points_local,
                            T_world_local=T_world_local,
                            reference_index=np.int64(part_ref))
        result["parts"][name] = {"mask_pixels": int(mask.sum()),
                                  "points": int(len(points_local)),
                                  "image_frame_id": int(scene.frame_ids[part_ref]),
                                  "T_world_local": T_world_local.tolist()}
    (output / "separate_preparation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def export_parts(source: str | Path, output: str | Path, *, seed: int = 42) -> dict:
    """Register each generated link to its own evidence, then export poses."""
    source, output = Path(source), Path(output)
    scene = Scene.load(output / "scene.npz")
    motion = load_motion(output)
    condition = Condition.load(source / "condition/condition.npz")
    ref = condition.reference_index
    canonical, world_reference, fits = {}, [], {}
    for part, name in enumerate(("base", "moving")):
        directory = output / "parts" / name
        mesh = trimesh.load(directory / "generation/whole_normalized.glb", force="mesh")
        with np.load(directory / "condition.npz", allow_pickle=False) as z:
            points, T_world_local = z["points_local"], z["T_world_local"]
            part_ref = int(z["reference_index"])
        aligned, fit = align_whole_mesh(mesh, points, seed=seed)
        aligned.export(directory / "aligned_local.glb")
        world = aligned.copy()
        world.apply_transform(T_world_local)
        world.export(directory / "condition_state_world.glb")
        part_mesh = world.copy()
        part_mesh.apply_transform(invert_transform(motion.T_world_part[part_ref, part]))
        canonical[name] = part_mesh
        reference_world = part_mesh.copy()
        reference_world.apply_transform(motion.T_world_part[ref, part])
        reference_world.export(directory / "reference_world.glb")
        world_reference.append(reference_world)
        fits[name] = {**fit, "vertices": int(len(mesh.vertices)),
                      "faces": int(len(mesh.faces)),
                      "image_frame_id": int(scene.frame_ids[part_ref]),
                      "canonical_frame": f"{name} local reference frame"}
    manifest = Manifest("of_3dat_separate", "rgb_only", scene.frame_ids.astype(int).tolist(),
                        {"rgb": "3dlg RGB", "depth": "estimated Depth Anything V2",
                         "masks": "SAM 3.1 whole object + residual-flow part masks",
                         "camera": "estimated background PnP",
                         "part_poses": "estimated rigid tracks",
                         "geometry": "two independent frozen Hunyuan3D-Omni image+point passes"},
                        units="estimated metres; absolute scale unverified", seed=seed,
                        stage_status={"prepare": "complete", "base_generation": "complete",
                                      "moving_generation": "complete", "export": "complete"})
    export_asset(output / "asset", canonical, motion.joint, motion.T_world_part,
                 manifest, urdf=True)
    composed = trimesh.util.concatenate(world_reference)
    composed.export(output / "asset/composed_reference.glb")
    composed.export(output / "asset/composed_reference.ply")
    result = {"method": "two separate frozen Hunyuan3D-Omni generations",
              "reference_frame_id": int(scene.frame_ids[ref]),
              "parts": fits, "composed_vertices": int(len(composed.vertices)),
              "composed_faces": int(len(composed.faces)),
              "split_whole_mesh": False,
              "source": str(source.resolve()),
              "limitation": "moving mask and estimated depth/camera/joint may be wrong; independent meshes may intersect"}
    (output / "reconstruction.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def run_separate(sample_id: str, *, source_output_root: str | Path = "outputs/of_3dat_sam31",
                 output_root: str | Path = "outputs/of_3dat_separate",
                 seed: int = 42, steps: int = 12, resolution: int = 128,
                 device: str = "cuda", resume: bool = False,
                 moving_reference: str = "max_state") -> Path:
    source = sample_output(source_output_root, sample_id)
    output = sample_output(output_root, sample_id)
    if not (source / "motion.npz").is_file():
        raise FileNotFoundError(f"complete source motion run missing: {source}")
    prior = output / "separate_preparation.json"
    if not (resume and prior.is_file() and
            (metadata := json.loads(prior.read_text())).get("source") == str(source.resolve())
            and metadata.get("moving_reference", "shared") == moving_reference
            and metadata.get("seed") == seed):
        if any((output / "parts" / name / "generation/whole_normalized.glb").is_file()
               for name in ("base", "moving")):
            raise ValueError("existing separate meshes use a different condition; choose a new output root")
        prepare_parts(source, output, seed=seed, moving_reference=moving_reference)
    names = ("base", "moving")
    needed = []
    for name in names:
        directory = output / "parts" / name / "generation"
        cached = directory / "generation.json"
        if not (resume and (directory / "whole_normalized.glb").is_file() and cached.is_file()):
            needed.append(name)
            continue
        previous = json.loads(cached.read_text())
        if (previous.get("seed") != seed or previous.get("steps") != steps
                or previous.get("octree_resolution") != resolution):
            needed.append(name)
    if needed:
        from .omni import HunyuanOmniAdapter
        adapter = HunyuanOmniAdapter(device=device)
        for name in needed:
            directory = output / "parts" / name
            with np.load(directory / "condition.npz", allow_pickle=False) as z:
                points = z["points_local"]
            adapter.run(directory / "reference.png", points, directory / "generation",
                        seed=seed, steps=steps, octree_resolution=resolution)
        del adapter
    if needed or not (resume and (output / "asset/links/base.glb").is_file() and
            (output / "asset/links/moving.glb").is_file() and
            (output / "reconstruction.json").is_file()):
        export_parts(source, output, seed=seed)
    return output
