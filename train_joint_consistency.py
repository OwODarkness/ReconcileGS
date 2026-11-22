"""Run cross-boundary joint refinement for one chunk."""

from argparse import ArgumentParser, Namespace
from dataclasses import asdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from arguments import ModelParams, OptimizationParams, PipelineParams
from joint_consistency_runner import JointConsistencyCoordinator, code_identity, read_configuration
from joint_owner_session import JointOwnerSession
from joint_training import write_refinement_completion


JOINT_CONFIG = Path(__file__).resolve().parent / "configs" / "joint_consistency_spatial_fc.json"


def run(args, dataset, opt, pipe):
    record = json.loads(args.run_manifest.read_text(encoding="utf-8"))
    config = record["training_config"]
    if record["format"] != "joint_consistency_run_v1" or opt.iterations != config["refine_iterations"]:
        raise ValueError("Joint run manifest and iteration budget do not match")
    network, coordinator = read_configuration(JOINT_CONFIG)
    if config["auxiliary"] != {"network": network.as_dict(), "coordinator": asdict(coordinator)}:
        raise ValueError("Joint configuration changed since the snapshots were prepared")
    if config["implementation"] != code_identity():
        raise ValueError("Joint training source changed since the snapshots were prepared")

    item = record["owners"][args.owner]
    base, destination = Path(item["base_model"]).resolve(), Path(item["output_dir"]).resolve()
    if base == destination or base.is_relative_to(destination):
        raise ValueError("Refinement output overlaps its source model")
    if (destination / "joint_refinement.json").is_file():
        raise FileExistsError(f"Refinement receipt already exists in {destination}")
    random.seed(coordinator.seed)
    np.random.seed(coordinator.seed)
    torch.manual_seed(coordinator.seed)
    dataset.source_path = item["source_chunk"]
    dataset.model_path = str(destination)
    session = JointOwnerSession(args.owner, dataset, opt, pipe, item["manifest_path"], base,
                                destination, {"seed": coordinator.seed,
                                              "data_workers": coordinator.data_workers,
                                              "training_config": config})
    try:
        checkpoint = JointConsistencyCoordinator(session, network, coordinator).run()
        (destination / "cfg_args").write_text(str(Namespace(**vars(dataset))), encoding="utf-8")
        write_refinement_completion(
            destination, item["manifest_path"], checkpoint, args.owner, record["run_id"], config,
            refinement_stats={"iterations_completed": session.owner_step, "aux_withdrawn": True,
                              "export_semantics": "legacy_pre_final_update"},
        )
    finally:
        session.close()


def main():
    parser = ArgumentParser(description=__doc__)
    model = ModelParams(parser)
    optimization = OptimizationParams(parser)
    pipeline = PipelineParams(parser)
    parser.add_argument("--run_manifest", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    args = parser.parse_args()
    run(args, model.extract(args), optimization.extract(args), pipeline.extract(args))


if __name__ == "__main__":
    main()
