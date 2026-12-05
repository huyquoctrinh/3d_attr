"""OF-3DAT command line interface for the local 3dlg single-joint trial."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .pipeline import STAGES, run, sample_output
from .scene import find_3dlg_view


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m of_3dat.cli", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    infer = sub.add_parser("infer", help="run resumable RGB-only reconstruction")
    infer.add_argument("--sample-id", required=True, help="3dlg split ID, e.g. partnet_mobility/...")
    infer.add_argument("--dataset-root", default="dataset/3dlg")
    infer.add_argument("--output-root", default="outputs/of_3dat")
    infer.add_argument("--max-frames", type=int, default=24)
    infer.add_argument("--seed", type=int, default=42)
    infer.add_argument("--steps", type=int, default=12)
    infer.add_argument("--resolution", type=int, default=128)
    infer.add_argument("--device", default="cuda")
    infer.add_argument("--backend", choices=("omni",), default="omni")
    infer.add_argument("--flow-backend", choices=("raft", "farneback"), default="raft")
    infer.add_argument("--stop-after", choices=STAGES, default="export")
    infer.add_argument("--resume", action="store_true")
    infer.add_argument("--dry-run", action="store_true")
    prepare = sub.add_parser("prepare", help="create an estimated RGB scene without generation")
    prepare.add_argument("--sample-id", required=True)
    prepare.add_argument("--dataset-root", default="dataset/3dlg")
    prepare.add_argument("--output-root", default="outputs/of_3dat")
    prepare.add_argument("--max-frames", type=int, default=24)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--resume", action="store_true")
    prepare.add_argument("--dry-run", action="store_true")
    check = sub.add_parser("check-env", help="check frozen-model sources and checkpoints")
    evaluate = sub.add_parser("evaluate", help="score a completed run with evaluator-only GT")
    evaluate.add_argument("--sample-id", required=True)
    evaluate.add_argument("--dataset-root", default="dataset/3dlg")
    evaluate.add_argument("--output-root", default="outputs/of_3dat")
    evaluate.add_argument("--seed", type=int, default=42)
    render = sub.add_parser("render", help="save a fixed-camera mesh animation GIF")
    render.add_argument("--sample-id", required=True)
    render.add_argument("--output-root", default="outputs/of_3dat")
    render.add_argument("--demo-root", default="demo_output/of_3dat")
    render.add_argument("--fps", type=int, default=5)
    whole = sub.add_parser("export-whole", help="export the unsplit full mesh in the estimated reference world frame")
    whole.add_argument("--sample-id", required=True)
    whole.add_argument("--output-root", default="outputs/of_3dat")
    apply_masks = sub.add_parser("apply-sam31", help="make a separate RGB scene with SAM 3.1 masks and refitted cameras")
    apply_masks.add_argument("--sample-id", required=True)
    apply_masks.add_argument("--mask-file", required=True)
    apply_masks.add_argument("--source-output-root", default="outputs/of_3dat")
    apply_masks.add_argument("--output-root", default="outputs/of_3dat_sam31")
    apply_masks.add_argument("--seed", type=int, default=42)
    separate = sub.add_parser("infer-separate", help="generate base and moving meshes independently from estimated part masks")
    separate.add_argument("--sample-id", required=True)
    separate.add_argument("--source-output-root", default="outputs/of_3dat_sam31")
    separate.add_argument("--output-root", default="outputs/of_3dat_separate")
    separate.add_argument("--seed", type=int, default=42)
    separate.add_argument("--steps", type=int, default=12)
    separate.add_argument("--resolution", type=int, default=128)
    separate.add_argument("--device", default="cuda")
    separate.add_argument("--resume", action="store_true")
    separate.add_argument("--moving-reference", choices=("shared", "max_state"),
                          default="max_state", help="use the shared frame or the most displaced visible drawer frame")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "check-env":
            import torch
            needed = {
                "omni_source": "third_party/hunyuan3d-omni/hy3dshape/pipelines/pipeline_generation_sit_omni.py",
                "omni_model": "checkpoints/hunyuan3d-omni/model/pytorch_model.bin",
                "omni_vae": "checkpoints/hunyuan3d-omni/vae/pytorch_model.bin",
                "depth_checkpoint": "checkpoints/depth_anything_v2/depth_anything_v2_metric_hypersim_vits.pth",
                "sam2_checkpoint": "checkpoints/sam2.1_hiera_tiny.pt",
                "sam31_source": "third_party/sam3/sam3/model_builder.py",
                "sam31_checkpoint": "checkpoints/sam3.1/sam3.1_multiplex.pt",
                "tapip3d_checkpoint": "checkpoints/tapip3d/tapip3d_final.pth",
                "xpart_checkpoint": "checkpoints/hunyuan3d-part/model/model.safetensors",
            }
            report = {"cuda_available": torch.cuda.is_available(),
                      "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                      "files": {name: Path(path).is_file() for name, path in needed.items()}}
            print(json.dumps(report, indent=2))
            return 0 if all(report["files"].values()) else 2
        if args.command in ("infer", "prepare"):
            view = find_3dlg_view(args.dataset_root, args.sample_id)
            output = sample_output(args.output_root, args.sample_id)
            stop_after = "prepare" if args.command == "prepare" else args.stop_after
            backend = "omni" if args.command == "prepare" else args.backend
            if args.dry_run:
                print(json.dumps({"sample_id": args.sample_id, "rgb": str(view),
                                  "output": str(output), "protocol": "rgb_only",
                                  "backend": backend, "stop_after": stop_after}, indent=2))
                return 0
            result = run(args.sample_id, dataset_root=args.dataset_root,
                         output_root=args.output_root, max_frames=args.max_frames,
                         seed=args.seed, steps=getattr(args, "steps", 12),
                         resolution=getattr(args, "resolution", 128),
                         resume=args.resume, stop_after=stop_after,
                         device=getattr(args, "device", "cuda"),
                         flow_backend=getattr(args, "flow_backend", "raft"))
            print(result.resolve())
        elif args.command == "evaluate":
            from .evaluate import evaluate_run
            result = evaluate_run(args.sample_id, dataset_root=args.dataset_root,
                                  output_root=args.output_root, seed=args.seed)
            print(json.dumps(result, indent=2))
        elif args.command == "render":
            from .render import render_gif
            output = sample_output(args.output_root, args.sample_id)
            demo = sample_output(args.demo_root, args.sample_id)
            result = render_gif(output, demo, fps=args.fps)
            print(result.resolve())
        elif args.command == "export-whole":
            from .reconstruct import export_full_object_mesh
            result = export_full_object_mesh(sample_output(args.output_root, args.sample_id))
            print(json.dumps(result, indent=2))
        elif args.command == "apply-sam31":
            from .scene import prepare_sam31_scene
            result = prepare_sam31_scene(
                sample_output(args.source_output_root, args.sample_id), args.mask_file,
                sample_output(args.output_root, args.sample_id), seed=args.seed)
            print(result.resolve())
        elif args.command == "infer-separate":
            from .separate import run_separate
            result = run_separate(args.sample_id,
                                  source_output_root=args.source_output_root,
                                  output_root=args.output_root, seed=args.seed,
                                  steps=args.steps, resolution=args.resolution,
                                  device=args.device, resume=args.resume,
                                  moving_reference=args.moving_reference)
            print(result.resolve())
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
