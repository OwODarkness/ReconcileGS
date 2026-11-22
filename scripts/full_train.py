import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def _sanitize_thread_env(environment):
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        value = environment.get(variable)
        if value is not None:
            try:
                if int(value) < 1:
                    raise ValueError
            except ValueError:
                environment[variable] = "1"
    return environment


_sanitize_thread_env(os.environ)

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from joint_consistency_runner import atomic_json, code_identity, read_configuration
from joint_interface_coverage import plan_interface_coverage
from joint_training import (
    build_snapshot_manifests,
    content_run_id,
    discover_interfaces,
    refinement_is_valid,
    source_fingerprint,
)
from scripts.post_train_v2 import hierarchy_tools, require_file
from utils.hierarchy_exposure import load_exposure_table
from utils.training_artifacts import CHECKPOINT_PAYLOAD
from train_joint_consistency import JOINT_CONFIG


TRAINING_ARGS = ("--eval", "--exposure_lr_init", "0.0")
INTERFACE_WIDTH = 0.10
ADJACENCY_TOLERANCE = 1e-3


def _point_cloud_checkpoint(model, iteration):
    directory = model / "point_cloud" / f"iteration_{iteration}"
    ply = directory / "point_cloud.ply"
    if ply.is_file():
        return require_file(ply)
    for name in CHECKPOINT_PAYLOAD[1:]:
        require_file(directory / name)
    return directory


def _validate_pretrain(model, iteration, *, scaffold=False):
    if scaffold:
        directory = model / "point_cloud" / f"iteration_{iteration}"
        checkpoint = require_file(directory / "point_cloud.ply")
    else:
        checkpoint = _point_cloud_checkpoint(model, iteration)
        directory = checkpoint if checkpoint.is_dir() else checkpoint.parent
    require_file(directory / "pc_info.txt")
    load_exposure_table(model / "exposure.json")
    return checkpoint


def _run(command):
    command = [str(item) for item in command]
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_DIR, check=True, env=_sanitize_thread_env(os.environ.copy()))


def _pretrain(args, chunks):
    common = ["--iterations", args.train_iterations, "--save_iterations", args.train_iterations,
              "-i", args.images_dir, *TRAINING_ARGS]
    if args.masks_dir:
        common += ["--alpha_masks", args.masks_dir]
    scaffold = args.output_dir / "scaffold"
    scaffold_checkpoint = _pretrain_model(args, scaffold, [
        sys.executable, "-u", "train_coarse.py", "-s", args.colmap_dir,
        "--skybox_num", args.skybox_num, "--data_loader_workers", args.data_workers, *common,
    ], scaffold=True)
    leaf_args = [
        sys.executable, "-u", "train_single.py", "-d", args.depths_dir or "",
        "--scaffold_file", scaffold_checkpoint.parent, "--skybox_locked", "--disable_viewer",
        "--data_workers", args.data_workers, *common,
    ]
    leaves = {}
    for chunk in chunks:
        source = args.chunks_dir / chunk
        model = args.output_dir / "trained_chunks" / chunk
        leaves[chunk] = _pretrain_model(
            args, model, [*leaf_args, "-s", source, "--bounds_file", source],
        )
    return scaffold_checkpoint.parent, leaves


def _pretrain_model(args, model, command, *, scaffold=False):
    try:
        artifact = _validate_pretrain(model, args.train_iterations, scaffold=scaffold)
    except (OSError, ValueError):
        pass
    else:
        print(f"Reusing pretrain checkpoint: {artifact}", flush=True)
        return artifact

    _run([*command, "--model_path", model])
    return _validate_pretrain(model, args.train_iterations, scaffold=scaffold)


def _run_joint(args, chunks, interfaces, leaves, network, coordinator, coverage, joint_owners):
    source_fingerprints = {chunk: source_fingerprint(path) for chunk, path in leaves.items()}
    config = {
        "refine_iterations": args.joint_refine_iterations,
        "source_leaf_iteration": args.train_iterations,
        "auxiliary": {"network": network.as_dict(), "coordinator": asdict(coordinator)},
        "interface_coverage": coverage,
        "interfaces": [asdict(item) for item in interfaces],
        "implementation": code_identity(),
        "extra_training_args": shlex.join(TRAINING_ARGS),
        "chunk_names": chunks,
        "source_fingerprints": source_fingerprints,
    }
    run_id = content_run_id(config, source_fingerprints)
    run_dir = args.output_dir / "joint_training" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    manifests = build_snapshot_manifests(
        interfaces, leaves, run_dir,
        width_fraction=INTERFACE_WIDTH, run_id=run_id, training_config=config,
        chunk_centers={
            chunk: (args.chunks_dir / chunk / "center.txt").read_text().split() for chunk in chunks
        },
    ) if joint_owners else {}
    owners = {}
    for owner in sorted(joint_owners):
        base = args.output_dir / "trained_chunks" / owner
        owners[owner] = {
            "manifest_path": str(Path(manifests[owner]).resolve()),
            "source_chunk": str(args.chunks_dir / owner),
            "base_model": str(base),
            "output_dir": str(base / "joint_refined" / run_id),
        }
    manifest = run_dir / "consistency_run.json"
    record = {"format": "joint_consistency_run_v1", "run_id": run_id,
              "training_config": config, "owners": owners,
              "post_only": {
                  chunk: {"checkpoint": str(leaves[chunk]), "exposure": str(args.output_dir /
                          "trained_chunks" / chunk / "exposure.json")}
                  for chunk in chunks if chunk not in joint_owners
              }}
    _write_run_record(manifest, record)
    for owner, item in owners.items():
        if _joint_leaf_ready(owner, item, run_id, config):
            print(f"Reusing spatial F+C joint leaf: {owner}", flush=True)
            continue
        _run_joint_owner(args, manifest, run_id, config, owner, item)
    return manifest


def _run_joint_owner(args, manifest, run_id, config, owner, item):
    command = [
        sys.executable, "-u", "train_joint_consistency.py",
        "--run_manifest", manifest, "--owner", owner,
        "--iterations", args.joint_refine_iterations, "-i", args.images_dir, "-d", args.depths_dir or "",
        *TRAINING_ARGS,
    ]
    if args.masks_dir:
        command += ["--alpha_masks", args.masks_dir]
    print(f"Training spatial F+C joint leaf: {owner}", flush=True)
    _run(command)
    if not _joint_leaf_ready(owner, item, run_id, config):
        raise RuntimeError(f"Missing valid joint checkpoint for {owner}")


def _write_run_record(path, record):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(json.dumps(record)):
            raise RuntimeError(f"Run inputs differ from {path}")
    else:
        atomic_json(path, record)


def _joint_leaf_ready(owner, item, run_id, config):
    model = Path(item["output_dir"])
    checkpoint = model / "point_cloud" / f"iteration_{config['refine_iterations']}"
    try:
        require_file(checkpoint / "point_cloud.ply")
        load_exposure_table(model / "exposure.json")
        stats = json.loads((model / "joint_refinement.json").read_text(encoding="utf-8"))["refinement_stats"]
    except (OSError, ValueError, KeyError):
        return False
    return (stats.get("aux_withdrawn") is True
            and stats.get("export_semantics") == "legacy_pre_final_update"
            and refinement_is_valid(model, item["manifest_path"], checkpoint, owner, run_id, config))


def _run_error_merge(args, manifest, scaffold, chunks):
    output = args.output_dir / "v2_post"
    command = [
        sys.executable, "-u", "scripts/post_train_v2.py",
        "--joint-run", manifest,
        "--active-chunks", args.chunks_dir, "--merger-chunks", args.merge_chunks_dir,
        "--chunk-order", *chunks, "--scaffold", scaffold,
        "--scene-exposure", scaffold.parents[1] / "exposure.json",
        "--images", args.images_dir, "--output", output,
        "--joint-iterations", args.joint_refine_iterations, "--iterations", args.post_iterations,
        "--data-workers", args.data_workers, "--hierarchy-build-dir", args.hierarchy_build_dir,
    ]
    if args.merge_reference_chunks:
        command += ["--reference-chunks", args.merge_reference_chunks]
    if args.masks_dir:
        command += ["--masks", args.masks_dir]
    _run(command)
    merged = require_file(output / "merged.hier")
    print(f"Merged hierarchy: {merged}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Train a ReconcileGS scene")
    parser.add_argument("--project_dir", type=Path, required=True)
    parser.add_argument("--merge_reference_chunks", type=Path,
                        help="Directory with frozen <chunk>/hierarchy.hier_opt references for Error Merge")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--joint_min_views", type=int,
                        help="Minimum owner training views per direction, defaults to the F+C sample quota")
    parser.add_argument("--joint_min_visible_centers", type=int, default=16,
                        help="Minimum sampled neighbor Gaussian centers inside an owner view")
    parser.add_argument("--colmap_dir", type=Path)
    parser.add_argument("--images_dir", type=Path)
    parser.add_argument("--depths_dir", type=Path)
    parser.add_argument("--masks_dir", type=Path)
    parser.add_argument("--chunks_dir", type=Path)
    parser.add_argument("--merge_chunks_dir", type=Path,
                        help="Chunk metadata for native merging, defaults to --chunks_dir")
    parser.add_argument("--train_iterations", type=int, default=7000,
                        help="Scaffold and independent leaf iterations")
    parser.add_argument("--joint_refine_iterations", type=int, default=3000)
    parser.add_argument("--post_iterations", type=int, default=4000)
    parser.add_argument("--data_workers", type=int, default=4)
    parser.add_argument("--skybox_num", type=int, default=100000)
    parser.add_argument("--hierarchy_build_dir", type=Path,
                        default=PROJECT_DIR / "submodules" / "gaussianhierarchy" / "build")
    args = parser.parse_args()
    if min(args.train_iterations, args.joint_refine_iterations, args.post_iterations) < 1:
        parser.error("Iteration counts must be positive")
    if args.joint_min_visible_centers < 1 or (args.joint_min_views is not None and args.joint_min_views < 1):
        parser.error("Coverage thresholds must be positive")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if args.data_workers < 0 or args.skybox_num < 0:
        parser.error("Worker and skybox counts must be nonnegative")
    network, coordinator = read_configuration(JOINT_CONFIG)
    from joint_consistency_aux import AuxSchedule
    try:
        AuxSchedule(network).boundaries(args.joint_refine_iterations)
        hierarchy_tools(args.hierarchy_build_dir)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    calibration = args.project_dir / "camera_calibration"
    args.colmap_dir = args.colmap_dir or calibration / "aligned"
    args.chunks_dir = args.chunks_dir or calibration / "chunks"
    args.merge_chunks_dir = args.merge_chunks_dir or args.chunks_dir
    args.images_dir = args.images_dir or calibration / "rectified" / "images"
    default_depths = calibration / "rectified" / "depths"
    if args.depths_dir is None and default_depths.is_dir():
        args.depths_dir = default_depths
    default_masks = calibration / "rectified" / "masks"
    if args.masks_dir is None and default_masks.is_dir():
        args.masks_dir = default_masks

    chunks = sorted(path.name for path in args.chunks_dir.iterdir() if path.is_dir())
    if len(chunks) < 2:
        parser.error("At least two active chunks are required")
    ready_path = args.output_dir / "joint_complete.json"
    run_args = {name: str(value) if isinstance(value, Path) else value
                for name, value in vars(args).items()}
    if ready_path.is_file():
        ready = json.loads(ready_path.read_text(encoding="utf-8"))
        if ready["args"] != run_args or ready["chunks"] != chunks:
            parser.error("Use a new --output_dir when changing inputs after Joint Train completed")
        manifest = Path(ready["joint_manifest"]["path"])
        if source_fingerprint(manifest) != ready["joint_manifest"]:
            raise RuntimeError(f"Completed joint manifest changed: {manifest}")
        scaffold = _validate_pretrain(args.output_dir / "scaffold", args.train_iterations, scaffold=True).parent
        _run_error_merge(args, manifest, scaffold, chunks)
        return

    interfaces = discover_interfaces(args.chunks_dir, width_fraction=INTERFACE_WIDTH,
                                     adjacency_tolerance=ADJACENCY_TOLERANCE)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scaffold, leaves = _pretrain(args, chunks)
    min_views = args.joint_min_views or coordinator.samples_per_direction
    min_centers = args.joint_min_visible_centers
    directions = plan_interface_coverage(interfaces, leaves, args.chunks_dir, args.images_dir,
                                         min_views=min_views, min_centers=min_centers)
    coverage = {"min_views": min_views, "min_visible_centers": min_centers, "directions": directions}
    eligible = [item for item in interfaces if directions[item.interface_id]["eligible"]]
    joint_owners = {item.primary for item in eligible}
    post_only = sorted(set(chunks) - joint_owners)
    print(f"Joint coverage: {len(eligible)}/{len(directions)} directed edges; "
          f"{len(joint_owners)} joint chunks; single-chunk Post-train: {post_only}",
          flush=True)
    post_root = args.output_dir / "v2_post"
    refs = args.merge_reference_chunks
    if joint_owners:
        if refs is None:
            parser.error("--merge_reference_chunks is required for chunks with eligible joint interfaces")
        if post_root.is_relative_to(refs) or refs.is_relative_to(post_root):
            parser.error("Frozen references and v2_post must use separate directory trees")
        for chunk in chunks:
            require_file(refs / chunk / "hierarchy.hier_opt")
    for chunk in chunks:
        require_file(args.merge_chunks_dir / chunk / "center.txt")
    manifest = _run_joint(args, chunks, eligible, leaves, network, coordinator, coverage, joint_owners)
    atomic_json(ready_path, {"args": run_args, "chunks": chunks, "joint_manifest": source_fingerprint(manifest)})
    _run_error_merge(args, manifest, scaffold, chunks)


if __name__ == "__main__":
    main()
