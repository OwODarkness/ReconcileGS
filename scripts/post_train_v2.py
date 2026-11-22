"""Build and refine chunk hierarchies, then merge the scene."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from utils.hierarchy_exposure import load_exposure_table, write_exposure_table
from utils.training_artifacts import CHECKPOINT_PAYLOAD


def require_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing or empty input: {path}")
    return path


def file_identity(path):
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def hierarchy_tools(build):
    suffix = ".exe" if os.name == "nt" else ""
    if os.name == "nt" and (build / "Release").is_dir():
        build = build / "Release"
    return tuple(require_file(build / f"GaussianHierarchy{tool}{suffix}") for tool in ("Creator", "Merger"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--joint-run", required=True, type=Path)
    parser.add_argument("--reference-chunks", type=Path)
    parser.add_argument("--active-chunks", required=True, type=Path)
    parser.add_argument("--merger-chunks", required=True, type=Path)
    parser.add_argument("--chunk-order", nargs="+", required=True)
    parser.add_argument("--scaffold", required=True, type=Path)
    parser.add_argument("--scene-exposure", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--joint-iterations", type=int, default=3000)
    parser.add_argument("--iterations", type=int, default=4000)
    parser.add_argument("--data-workers", type=int, default=4)
    parser.add_argument("--train-test-exp", action="store_true")
    parser.add_argument("--hierarchy-build-dir", type=Path,
                        default=PROJECT / "submodules" / "gaussianhierarchy" / "build")
    args = parser.parse_args()
    order = args.chunk_order
    if len(order) < 2 or len(set(order)) != len(order):
        parser.error("--chunk-order must contain at least two distinct chunk IDs")
    if args.joint_iterations < 1 or args.iterations < 1 or args.data_workers < 0:
        parser.error("Iteration counts must be positive and --data-workers non-negative")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())

    reference_root = args.reference_chunks
    output = args.output
    if reference_root and (output.is_relative_to(reference_root) or reference_root.is_relative_to(output)):
        parser.error("--output and --reference-chunks must use separate directory trees")
    plan_path = output / "posttrain_plan.json"
    trained_chunks = output / "trained_chunks"
    creator, merger = hierarchy_tools(args.hierarchy_build_dir)
    require_file(args.scaffold / "point_cloud.ply")
    require_file(args.scaffold / "pc_info.txt")
    exposures = load_exposure_table(args.scene_exposure)
    run = json.loads(require_file(args.joint_run).read_text(encoding="utf-8"))
    owners, post_only = run["owners"], run.get("post_only", {})
    if set(owners) & set(post_only) or set(order) != set(owners) | set(post_only):
        parser.error("--chunk-order must match the disjoint joint and Post-train-only chunks in --joint-run")
    if owners and reference_root is None:
        parser.error("--reference-chunks is required for Error Merge Post-train")

    leaves, exposure_files, contexts, owner_exposures = {}, {}, {}, {}
    payloads = {}
    centers = []
    for chunk in order:
        if Path(chunk).name != chunk or chunk in (".", ".."):
            parser.error(f"Invalid chunk ID: {chunk}")
        if chunk in owners:
            owner = Path(owners[chunk]["output_dir"]).resolve()
            leaves[chunk] = owner / "point_cloud" / f"iteration_{args.joint_iterations}" / "point_cloud.ply"
            exposure_files[chunk] = owner / "exposure.json"
        else:
            leaves[chunk] = Path(post_only[chunk]["checkpoint"]).resolve()
            exposure_files[chunk] = Path(post_only[chunk]["exposure"]).resolve()
            owner = exposure_files[chunk].parent
        if owner == output or output in owner.parents or owner in output.parents:
            parser.error("--output must be separate from source model directories")
        owner_exposures[chunk] = load_exposure_table(exposure_files[chunk])
        leaf = leaves[chunk]
        if leaf.is_dir():
            payloads[chunk] = [leaf / name for name in sorted(CHECKPOINT_PAYLOAD[1:])]
        else:
            payloads[chunk] = [leaf]
        if owners:
            contexts[chunk] = require_file(reference_root / chunk / "hierarchy.hier_opt")
        center = require_file(args.merger_chunks / chunk / "center.txt")
        centers.append(center)

    plan = {
        "args": {name: str(value) if isinstance(value, Path) else value
                 for name, value in vars(args).items()},
        "files": [file_identity(path) for path in (
            args.joint_run, args.scene_exposure, creator, merger,
            args.scaffold / "point_cloud.ply", args.scaffold / "pc_info.txt",
        )] + [file_identity(require_file(path)) for files in payloads.values() for path in files] + [file_identity(path) for path in (*exposure_files.values(), *contexts.values(), *centers)],
    }
    if plan_path.is_file():
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            parser.error("Resume inputs differ from the existing post-training plan")
    else:
        if output.exists() and any(output.iterdir()):
            parser.error("Use an empty --output directory for a new run")
        from joint_consistency_runner import atomic_json

        output.mkdir(parents=True, exist_ok=True)
        atomic_json(plan_path, plan)

    for chunk in order:
        chunk_output = trained_chunks / chunk
        optimized = chunk_output / "hierarchy.hier_opt"
        receipt = chunk_output / "posttrain_provenance.json"
        iterations = args.iterations if chunk in owners else args.joint_iterations
        if receipt.is_file() and optimized.is_file() and optimized.stat().st_size:
            reusable = False
            try:
                provenance = json.loads(receipt.read_text(encoding="utf-8"))
                reusable = (provenance["iterations"] == iterations
                            and ("merge_compatible" in provenance) == (chunk in owners)
                            and load_exposure_table(chunk_output / "exposure.json") == owner_exposures[chunk])
            except (OSError, ValueError, KeyError):
                pass
            if reusable:
                print(f"Reusing completed post-train for {chunk}", flush=True)
                continue
        chunk_output.mkdir(parents=True, exist_ok=True)
        receipt.unlink(missing_ok=True)
        source = args.active_chunks / chunk
        leaf = leaves[chunk]
        if leaf.is_dir():
            from joint_training import ensure_ply_checkpoint
            with TemporaryDirectory(dir=chunk_output) as temporary:
                ply = ensure_ply_checkpoint(leaf, output_path=Path(temporary) / "point_cloud.ply")
                subprocess.run([creator, ply, source, chunk_output, args.scaffold], cwd=PROJECT, check=True)
        else:
            subprocess.run([creator, leaf, source, chunk_output, args.scaffold], cwd=PROJECT, check=True)
        command = [
            sys.executable, "-u", "train_post.py",
            "--iterations", str(iterations), "--feature_lr", "0.0005",
            "--opacity_lr", "0.01", "--scaling_lr", "0.001",
            "--exposure_lr_init", "0.0", "--eval", "--skybox_locked",
            "--data_workers", str(args.data_workers), "-i", str(args.images),
            "--scaffold_file", str(args.scaffold), "-s", str(source),
            "--model_path", str(chunk_output), "--hierarchy", str(chunk_output / "hierarchy.hier"),
            "--exposure_file", str(exposure_files[chunk]),
        ]
        if args.masks:
            command += ["--alpha_masks", str(args.masks)]
        if args.train_test_exp:
            command.append("--train_test_exp")
        if chunk in owners:
            command += ["--merge_compatible_training", "--merger_chunk_id", chunk,
                        "--merger_chunk_order", *order, "--merger_chunks_dir", str(args.merger_chunks)]
            for neighbor in order:
                if neighbor != chunk:
                    command += ["--merge_context_hierarchy", f"{neighbor}={contexts[neighbor]}"]
        print(f"{chunk}: {iterations}-step {'Error Merge' if chunk in owners else 'single-chunk'} Post-train",
              flush=True)
        subprocess.run(command, cwd=PROJECT, check=True)
        require_file(optimized)
        require_file(receipt)
        if load_exposure_table(chunk_output / "exposure.json") != owner_exposures[chunk]:
            raise RuntimeError(f"{chunk}: Post-train exposure differs from its source leaf")

    merged = output / "merged.hier"
    temporary = output / f".merged.{uuid4().hex}.hier"
    try:
        subprocess.run([merger, trained_chunks, "0", args.merger_chunks, temporary, *order],
                       cwd=PROJECT, check=True)
        require_file(temporary)
        write_exposure_table(output / "exposure.json", exposures)
        os.replace(temporary, merged)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
