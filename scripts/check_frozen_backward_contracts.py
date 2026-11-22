"""Compare owner-only CUDA backward with full gradients through frozen occluders."""

import argparse
import json
from pathlib import Path

import torch

from diff_gaussian_rasterization import (GaussianRasterizationSettings,
                                        rasterize_gaussians,
                                        rasterize_gaussians_with_frozen)


def _inputs(count, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    xyz = torch.randn((count, 3), generator=generator, device="cuda") * .25
    xyz[:, 2] = torch.linspace(1.0, 3.0, count, device="cuda")
    sh = torch.randn((count, 16, 3), generator=generator, device="cuda") * .1
    return (xyz, torch.zeros_like(xyz), sh, torch.empty(0, device="cuda"),
            torch.full((count, 1), .4, device="cuda"),
            torch.full((count, 3), .18, device="cuda"),
            torch.tensor([[1., .1, .2, .3]], device="cuda").expand(count, 4).contiguous(),
            torch.empty(0, device="cuda"))


def _settings(depth):
    empty = torch.empty(0, device="cuda", dtype=torch.int32)
    return GaussianRasterizationSettings(32, 32, .6, .6, torch.full((3,), .3, device="cuda"),
        1., torch.eye(4, device="cuda"), torch.eye(4, device="cuda"), 3,
        torch.zeros(3, device="cuda"), False, False, empty, empty,
        torch.empty(0, device="cuda"), empty, depth)


def run_checks():
    maximum, pixels, cases = 0., 0., 0
    for owned_count, frozen_count in ((0, 7), (1, 9), (7, 13), (11, 0)):
        for depth in (False, True):
            for colors in (False, True):
                for covariance in (False, True):
                    owner, frozen = list(_inputs(owned_count, 17)), list(_inputs(frozen_count, 29))
                    if colors:
                        for values in (owner, frozen):
                            values[3] = torch.sigmoid(values[0])
                            values[2] = torch.empty(0, device="cuda")
                    if covariance:
                        for values in (owner, frozen):
                            values[7] = torch.tensor([[.04, .001, .002, .03, .001, .02]], device="cuda").expand(values[0].shape[0], 6).contiguous()
                            values[5] = values[6] = torch.empty(0, device="cuda")
                    outputs, gradients = [], []
                    for optimized in (False, True):
                        inputs = tuple(value.detach().clone().requires_grad_(value.ndim > 1) for value in owner)
                        if optimized:
                            out = rasterize_gaussians_with_frozen(inputs, tuple(frozen), _settings(depth))
                        else:
                            full = tuple(torch.cat((a, b), dim=0) if a.numel() or b.numel() else a
                                         for a, b in zip(inputs, frozen))
                            out = rasterize_gaussians(*full, _settings(depth))
                        loss = out[0].square().mean()
                        if depth:
                            loss = loss + out[2].square().mean() * .1
                        loss.backward()
                        outputs.append(out[0].detach())
                        gradients.append([value.grad for value in inputs])
                    pixels = max(pixels, (outputs[0] - outputs[1]).abs().max().item())
                    for a, b in zip(*gradients):
                        if a is None or b is None:
                            if a is not b:
                                raise AssertionError("gradient presence changed")
                        elif a.numel():
                            maximum = max(maximum, (a - b).abs().max().item())
                    cases += 1
    if pixels > 1e-7 or maximum > 2e-6:
        raise AssertionError(f"frozen backward changed owner pixels/gradients: {pixels}, {maximum}")
    return {"status": "passed", "cases": cases, "pixel_max_abs": pixels, "gradient_max_abs": maximum}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json_output", type=Path)
    args = parser.parse_args()
    report = run_checks()
    if args.json_output:
        args.json_output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
