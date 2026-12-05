"""Fixed-camera GIF of the exported articulated mesh beside RGB frames."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from kg_sam3d.motion.kinematics import invert_transform, project, transform_points
from .pipeline import load_motion
from .scene import Scene


def _rasterize(points_cam: np.ndarray, colors: np.ndarray,
               K: np.ndarray, height: int, width: int) -> np.ndarray:
    image = np.full((height, width, 3), 245, np.uint8)
    z = points_cam[:, 2]
    uv = project(points_cam, K)
    valid = np.isfinite(uv).all(1) & (z > .05)
    xy = np.rint(uv[valid]).astype(int)
    depths = z[valid]
    shades = colors[valid]
    valid_xy = (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    xy, depths, shades = xy[valid_xy], depths[valid_xy], shades[valid_xy]
    order = np.argsort(depths)[::-1]
    image[xy[order, 1], xy[order, 0]] = shades[order]
    covered = (image != 245).any(2).astype(np.uint8)
    # Fill single-pixel holes in the point rendering without changing camera.
    # Dilating RGB would propagate the bright background into the mesh. Copy
    # foreground colors from their nearest covered pixel instead.
    missing = covered == 0
    _, labels = cv2.distanceTransformWithLabels(missing.astype(np.uint8),
                                                cv2.DIST_L2, 3,
                                                labelType=cv2.DIST_LABEL_PIXEL)
    visible_y, visible_x = np.where(covered > 0)
    if len(visible_y):
        nearest = np.clip(labels.astype(np.int64) - 1, 0, len(visible_y) - 1)
        expanded = cv2.dilate(covered, np.ones((2, 2), np.uint8)).astype(bool)
        holes = expanded & missing
        image[holes] = image[visible_y[nearest[holes]], visible_x[nearest[holes]]]
    return image


def render_gif(run_dir: str | Path, demo_dir: str | Path, *, fps: int = 5,
               max_frames: int = 16, seed: int = 42) -> Path:
    run_dir, demo_dir = Path(run_dir), Path(demo_dir)
    if not (run_dir / "asset/links/moving.glb").is_file():
        raise FileNotFoundError(f"OF-3DAT moving mesh missing: {run_dir}")
    if fps < 1:
        raise ValueError("fps must be positive")
    scene = Scene.load(run_dir / "scene.npz")
    motion = load_motion(run_dir)
    condition = np.load(run_dir / "condition/condition.npz", allow_pickle=False)
    ref = int(condition["reference_index"])
    K = scene.K if scene.K.ndim == 2 else scene.K[ref]
    T_cam_world = invert_transform(scene.T_world_cam[ref])
    surfaces, colors = [], []
    for name, color in (("base", [45, 165, 163]), ("moving", [232, 139, 68])):
        mesh = trimesh.load(run_dir / f"asset/links/{name}.glb", force="mesh")
        points, _ = trimesh.sample.sample_surface(mesh, 250_000, seed=seed)
        surfaces.append(points)
        colors.append(np.tile(np.asarray(color, np.uint8), (len(points), 1)))
    h, w = scene.rgb.shape[1:3]
    ids = np.unique(np.linspace(0, len(scene.rgb)-1,
                                min(max_frames, len(scene.rgb))).round().astype(int))
    frames = []
    for t in ids:
        cam_points = []
        for part in (0, 1):
            world = transform_points(motion.T_world_part[t, part], surfaces[part])
            cam_points.append(transform_points(T_cam_world, world))
        right = _rasterize(np.concatenate(cam_points), np.concatenate(colors), K, h, w)
        left = scene.rgb[t]
        canvas = Image.fromarray(np.concatenate((left, right), axis=1))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, 2*w, 29), fill=(255, 255, 255))
        draw.text((10, 7), f"RGB frame {int(scene.frame_ids[t])}", fill=(0, 0, 0))
        draw.text((w+10, 7), "OF-3DAT mesh | fixed reference camera", fill=(0, 0, 0))
        frames.append(np.asarray(canvas))
    demo_dir.mkdir(parents=True, exist_ok=True)
    output = demo_dir / "articulated_mesh.gif"
    imageio.mimsave(output, frames, duration=1 / fps, loop=0)
    preview = Image.fromarray(frames[len(frames)//2])
    preview.save(demo_dir / "preview.png")
    separate = (run_dir / "asset/composed_reference.glb").is_file()
    if separate:
        for name in ("base", "moving"):
            shutil.copy2(run_dir / f"asset/links/{name}.glb", demo_dir / f"{name}.glb")
            shutil.copy2(run_dir / f"parts/{name}/reference.png",
                         demo_dir / f"{name}_input_mask.png")
        for suffix in ("glb", "ply"):
            shutil.copy2(run_dir / f"asset/composed_reference.{suffix}",
                         demo_dir / f"composed_reference.{suffix}")
        isolated = Image.new("RGB", (2 * w, 2 * h), "white")
        for part, name in enumerate(("base", "moving")):
            input_image = Image.open(run_dir / f"parts/{name}/reference.png").convert("RGBA")
            input_rgb = Image.new("RGBA", input_image.size, (245, 245, 245, 255))
            input_rgb.alpha_composite(input_image)
            isolated.paste(input_rgb.convert("RGB"), (0, part * h))
            world = transform_points(motion.T_world_part[ref, part], surfaces[part])
            cam = transform_points(T_cam_world, world)
            isolated.paste(Image.fromarray(_rasterize(cam, colors[part], K, h, w)),
                           (w, part * h))
        draw = ImageDraw.Draw(isolated)
        for part, name in enumerate(("base", "moving")):
            draw.rectangle((0, part * h, 2 * w, part * h + 30), fill=(255, 255, 255))
            draw.text((10, part * h + 7), f"{name} input mask", fill=(0, 0, 0))
            draw.text((w + 10, part * h + 7), f"{name} generated mesh", fill=(0, 0, 0))
        isolated.save(demo_dir / "parts_preview.png")
    whole_src = run_dir / "asset/full_object_reference.glb"
    if whole_src.is_file():
        for suffix in ("glb", "ply"):
            src = run_dir / f"asset/full_object_reference.{suffix}"
            if src.is_file():
                shutil.copy2(src, demo_dir / src.name)
        whole_mesh = trimesh.load(whole_src, force="mesh")
        whole_points, _ = trimesh.sample.sample_surface(whole_mesh, 250_000, seed=seed)
        whole_cam = transform_points(T_cam_world, whole_points)
        whole_rgb = _rasterize(whole_cam,
                               np.tile(np.array([105, 121, 140], np.uint8),
                                       (len(whole_points), 1)), K, h, w)
        whole_preview = Image.fromarray(np.concatenate((scene.rgb[ref], whole_rgb), axis=1))
        whole_preview.save(demo_dir / "full_object_preview.png")
    if separate:
        links = ("[Isolated inputs and meshes](parts_preview.png) · "
                 "[Base GLB](base.glb) · [Moving GLB](moving.glb) · "
                 "[Composed reference GLB](composed_reference.glb) · "
                 "[Composed reference PLY](composed_reference.ply)")
        note = ("Each link was independently generated by frozen Hunyuan3D-Omni from its "
                "estimated part mask and fused points. The combined GLB is a rigid reference-state "
                "snapshot; the separate link GLBs and URDF are the articulated asset. "
                "This trial does not split a generated whole mesh.\n")
    else:
        links = ("[Full mesh GLB](full_object_reference.glb) · "
                 "[Full mesh PLY](full_object_reference.ply) · "
                 "[Full mesh preview](full_object_preview.png)")
        note = ("The full mesh is Hunyuan3D-Omni output in the estimated reference world frame. "
                "It is a single rigid mesh; the link meshes are separate. "
                "This run uses a geometric part-split fallback, not X-Part.\n")
    (demo_dir / "README.md").write_text(
        f"# OF-3DAT review\n\n[Mesh animation](articulated_mesh.gif) · [Preview](preview.png) · "
        f"{links}\n\n"
        "The left panel is the input RGB video. The right panel uses one fixed reference camera "
        "and the estimated joint states. Teal is the base; orange is the moving link. "
        + note)
    return output
