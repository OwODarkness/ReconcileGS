"""Alternate fitting interface networks and updating one Gaussian owner."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

import torch

from joint_consistency_aux import AuxSchedule, JointConsistencyConfig
from joint_consistency_training import AuxTrainingBatch, InterfaceAuxRegistry, InterfaceAuxTrainer
from joint_owner_session import PARAMETERS, interface_crop


@dataclass(frozen=True)
class CoordinatorConfig:
    round_window: int = 256
    samples_per_direction: int = 12
    sample_attempts: int = 48
    aux_steps: int = 24
    crop_size: int = 128
    halo: int = 16
    cache_bytes: int = 256 * 1024 * 1024
    data_workers: int = 2
    seed: int = 0


def read_configuration(path):
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    return JointConsistencyConfig(**values["network"]), CoordinatorConfig(**values["coordinator"])


def code_identity():
    root = Path(__file__).resolve().parent
    files = (*root.glob("joint_*.py"), root / "train_joint_consistency.py",
             root / "gaussian_renderer" / "__init__.py", root / "scene" / "gaussian_model.py")
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for path in files
    }


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


_CROP_FIELDS = ("features", "composite", "target", "mask", "validity")


class JointConsistencyCoordinator:
    def __init__(self, session, network, config):
        self.session = session
        self.config = config
        self.schedule = AuxSchedule(network)
        self.total = session.opt.iterations
        self.schedule.boundaries(self.total)
        neighbors = [record["neighbor"] for record, _, _ in session.snapshots]
        if not neighbors:
            raise ValueError(f"{session.owner}: no neighbor snapshots for joint training")
        # The detached FP16 crop cache is bounded independently of scene size.
        sample_bytes = (network.feature_channels + 8) * 2 * (config.crop_size + 2 * config.halo) ** 2
        self.sample_quota = min(config.samples_per_direction, config.cache_bytes // (len(neighbors) * sample_bytes))
        if self.sample_quota < 1:
            raise ValueError("Crop cache cannot hold one sample per neighbor")
        self.registry = InterfaceAuxRegistry(neighbors, network).cuda()
        self.trainer = InterfaceAuxTrainer(self.registry)

    @torch.no_grad()
    def _collect(self, round_index):
        session, config = self.session, self.config
        samples = {neighbor: [] for neighbor in self.registry.neighbors}
        seen = set()
        for attempt in range(config.sample_attempts):
            camera = session.next_camera(auxiliary=True)
            if camera.image_name in seen:
                continue
            seen.add(camera.image_name)
            batch = session.build_batch(camera, need_features=True, auxiliary=True)
            crops = []
            for view in batch.interfaces:
                if len(samples[view.neighbor]) < self.sample_quota:
                    sample, _, _ = interface_crop(
                        batch, view, camera, session.owner, crop_size=config.crop_size,
                        halo=config.halo, token=f"aux:{round_index}:{attempt}",
                    )
                    crops.append(sample)
            if crops:
                covered = torch.stack([crop.mask.any() for crop in crops]).tolist()
                for crop, has_support in zip(crops, covered):
                    if has_support:
                        packed = torch.cat([getattr(crop, field) for field in _CROP_FIELDS], dim=1)
                        samples[crop.neighbor].append(packed.to(device="cpu", dtype=torch.float16))
            if all(len(crops) == self.sample_quota for crops in samples.values()):
                break
        return samples

    def run(self):
        session, config = self.session, self.config
        round_index = 0
        while session.owner_step < self.total:
            step = session.owner_step
            phase = self.schedule.at(step, self.total)
            end = self.schedule.round_end(step, self.total, config.round_window)
            if phase.train_aux:
                for neighbor, crops in self._collect(round_index).items():
                    if crops:
                        packed = torch.cat(crops).to(device="cuda", dtype=torch.float32)
                        batch = AuxTrainingBatch(neighbor, *packed.split((self.registry.config.feature_channels, 3, 3, 1, 1), dim=1))
                        self.trainer.fit_edge(batch, config.aux_steps)
            losses = []
            while session.owner_step < end:
                phase = self.schedule.at(session.owner_step, self.total)
                losses.append(session.step(phase, self.registry, crop_size=config.crop_size, halo=config.halo))
            if not bool(torch.stack(losses).isfinite().all()):
                raise RuntimeError(f"{session.owner}: nonfinite joint training loss")
            print(f"{session.owner}: joint training {end}/{self.total} ({phase.name})", flush=True)
            round_index += 1
        if not bool(torch.stack([getattr(session.model, name).isfinite().all() for name in PARAMETERS]).all()):
            raise RuntimeError(f"{session.owner}: nonfinite parameters in the refined leaf")
        return session.export_leaf()
