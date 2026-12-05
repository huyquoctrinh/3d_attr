"""Frozen SAM 3.1 video masks from an existing RGB-only scene.

Run this stage in the separate Python 3.12 / PyTorch 2.10 environment. It
reads RGB frames only from scene.npz; depth and GT are never passed to SAM.
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import time
import types

import numpy as np
from PIL import Image


SOURCE_COMMIT = "31cb7e624e4fe95301b1be1d4e809111593d2e45"
CHECKPOINT_REVISION = "daa63191845a41281374e725f4c9e51c7a824460"
CHECKPOINT_SHA256 = "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"


def _compatible_predictor(checkpoint: Path):
    """Bridge one upstream start_session/init_state keyword mismatch."""
    import torch
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    predictor = build_sam3_multiplex_video_predictor(
        checkpoint_path=str(checkpoint), use_fa3=False, use_rope_real=False,
        compile=False, warm_up=False, async_loading_frames=False)
    original = predictor.model.init_state

    def init_state_compatible(self, *args, offload_state_to_cpu=False, **kwargs):
        if offload_state_to_cpu:
            raise ValueError("SAM 3.1 multiplex does not support state CPU offload")
        return original(*args, **kwargs)

    predictor.model.init_state = types.MethodType(init_state_compatible, predictor.model)
    return predictor


def _one_object(output: dict, object_id: int | None = None) -> tuple[int | None, np.ndarray | None]:
    ids = np.asarray(output["out_obj_ids"]).reshape(-1)
    masks = np.asarray(output["out_binary_masks"], bool)
    if masks.ndim != 3 or len(ids) != len(masks):
        raise ValueError("SAM 3.1 returned incompatible object IDs and masks")
    if object_id is None:
        if not len(ids):
            return None, None
        selected = int(np.argmax(masks.sum((1, 2))))
        return int(ids[selected]), masks[selected]
    hit = np.flatnonzero(ids == object_id)
    return object_id, masks[int(hit[0])] if len(hit) else None


def segment_scene(scene_path: str | Path, output: str | Path, *,
                  prompt: str, checkpoint: str | Path = "checkpoints/sam3.1/sam3.1_multiplex.pt",
                  resume: bool = False) -> Path:
    scene_path, output, checkpoint = Path(scene_path), Path(output), Path(checkpoint)
    if not scene_path.is_file() or not checkpoint.is_file():
        raise FileNotFoundError("scene.npz or SAM 3.1 checkpoint is missing")
    if not prompt.strip():
        raise ValueError("SAM 3.1 needs a nonempty object text prompt")
    result_path = output / "masks.npz"
    manifest_path = output / "manifest.json"
    if resume and result_path.is_file() and manifest_path.is_file():
        previous = json.loads(manifest_path.read_text())
        if (previous.get("prompt") == prompt
                and previous.get("source_scene") == str(scene_path.resolve())
                and previous.get("checkpoint_sha256") == CHECKPOINT_SHA256):
            return result_path
    with np.load(scene_path, allow_pickle=False) as data:
        rgb, frame_ids = data["rgb"], data["frame_ids"]
    if rgb.ndim != 4 or rgb.dtype != np.uint8 or len(rgb) < 2:
        raise ValueError("scene RGB must be uint8 [T,H,W,3], T>=2")
    output.mkdir(parents=True, exist_ok=True)
    frame_dir = output / "frames"
    frame_dir.mkdir(exist_ok=True)
    for t, frame in enumerate(rgb):
        Image.fromarray(frame).save(frame_dir / f"{t:05d}.jpg", quality=95)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("SAM 3.1 multiplex requires CUDA")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    # The official builder first probes a tracker-only module against the
    # combined detector/tracker checkpoint and prints thousands of expected
    # unmatched keys. Preserve that upstream output as a diagnostic file.
    with (output / "model_load.log").open("w") as log, contextlib.redirect_stdout(log):
        predictor = _compatible_predictor(checkpoint)
    session = predictor.handle_request(request={
        "type": "start_session", "resource_path": str(frame_dir.resolve()),
        "offload_video_to_cpu": True})["session_id"]
    masks = np.zeros(rgb.shape[:3], bool)
    first = predictor.handle_request(request={
        "type": "add_prompt", "session_id": session,
        "frame_index": 0, "text": prompt})["outputs"]
    object_id, first_mask = _one_object(first)
    if object_id is None or first_mask is None or first_mask.sum() < 100:
        raise ValueError(f"SAM 3.1 found no usable object for prompt {prompt!r}")
    masks[0] = first_mask
    for response in predictor.handle_stream_request(request={
            "type": "propagate_in_video", "session_id": session,
            "propagation_direction": "forward"}):
        frame_index = int(response["frame_index"])
        if not 0 <= frame_index < len(masks):
            continue
        _, chosen = _one_object(response["outputs"], object_id)
        if chosen is not None:
            masks[frame_index] = chosen
    predictor.handle_request(request={"type": "close_session", "session_id": session})
    if np.count_nonzero(masks.sum((1, 2)) > 100) < len(masks) // 2:
        raise ValueError("SAM 3.1 lost the prompted object in most frames")
    np.savez_compressed(result_path, masks=masks, frame_ids=frame_ids,
                        object_id=np.int64(object_id))
    for t in (0, len(rgb) // 2, len(rgb) - 1):
        overlay = rgb[t].copy()
        overlay[masks[t]] = (0.55 * overlay[masks[t]] +
                             0.45 * np.array([0, 230, 210])).astype(np.uint8)
        Image.fromarray(overlay).save(output / f"mask_{t:02d}.png")
    report = {"model": "facebook/sam3.1 multiplex", "source_commit": SOURCE_COMMIT,
              "checkpoint_revision": CHECKPOINT_REVISION,
              "checkpoint_sha256": CHECKPOINT_SHA256,
              "source_scene": str(scene_path.resolve()), "prompt": prompt,
              "object_id": object_id, "frame_ids": frame_ids.tolist(),
              "mask_area_pixels": masks.sum((1, 2)).astype(int).tolist(),
              "wall_seconds": time.perf_counter() - start,
              "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
              "weights_frozen": True}
    manifest_path.write_text(json.dumps(report, indent=2) + "\n")
    return result_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/sam3.1/sam3.1_multiplex.pt")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    result = segment_scene(args.scene, args.output, prompt=args.prompt,
                           checkpoint=args.checkpoint, resume=args.resume)
    print(result.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
