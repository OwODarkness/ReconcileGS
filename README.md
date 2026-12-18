
# ReconcileGS

This is the official implementation of ReconcileGS.

[![ReconcileGS paper pipeline showing cross-boundary joint training and Error-guided Merge](assets/reconcilegs_pipeline.png)](assets/reconcilegs_pipeline.png)

## Rendering comparisons



https://github.com/user-attachments/assets/9ac1d89d-a109-4fec-9ab8-1a5bfd8e77c0



https://github.com/user-attachments/assets/f46d3f52-8806-4637-a5b6-cd52f58c646a


## System requirements

Use a CUDA-capable NVIDIA GPU and a CUDA toolkit and C++ compiler compatible
with the PyTorch build. Scene size, image resolution, and the number of
reference hierarchies determine GPU memory use.

| Component | Reference environment |
| --- | --- |
| OS | Ubuntu |
| GPU | NVIDIA GeForce RTX 4080 SUPER |
| Python | 3.12.13 |
| PyTorch / torchvision | 2.3.0 / 0.18.0, CUDA 11.8 wheels |
| Native toolchain | CUDA Toolkit 11.8, CMake 3.30.3, Ninja 1.11.1 |

## Installation

Run these commands from the repository root. Install GCC and G++ compatible
with your CUDA toolkit before building the native tools.

```bash
conda create -n reconcilegs python=3.12 -y
conda activate reconcilegs
python -m pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install setuptools wheel ninja
python -m pip install --no-build-isolation -r requirements.txt
cmake -G Ninja -S submodules/gaussianhierarchy -B submodules/gaussianhierarchy/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_TRY_COMPILE_CONFIGURATION=Release
cmake --build submodules/gaussianhierarchy/build --config Release --parallel
```

The modified CUDA extensions are included under `submodules/` as source.
Use a compiler supported by the installed CUDA toolkit and set `CUDA_HOME`
if PyTorch cannot locate it.

## Dataset and reference hierarchies

- H3DGS calibrated scenes. [SmallCity](https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/datasets/full_scenes/small_city.zip) and [Campus](https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/datasets/full_scenes/campus.zip).
- Zip-NeRF undistorted scenes used in the paper. [London](https://storage.googleapis.com/gresearch/refraw360/zipnerf-undistorted/london.zip) and [Alameda](https://storage.googleapis.com/gresearch/refraw360/zipnerf-undistorted/alameda.zip). [Dataset page](https://smerf-3d.github.io/).

Place the calibrated COLMAP scene under `camera_calibration/` in the dataset
directory. The default inputs are `aligned/sparse/0`, `chunks/<chunk>/sparse/0`,
and `rectified/images`. Each chunk needs `center.txt` and `extent.txt`.
Depth maps and alpha masks are read from `rectified/depths` and
`rectified/masks` when present. For held-out evaluation, declare the test views
in `sparse/0/test.txt` for the aligned scene and for each chunk.

For raw images, run `preprocess/generate_colmap.py` and
`preprocess/generate_chunks.py` with `--project_dir` pointing to the dataset.
These scripts require COLMAP on `PATH`. The optional
`preprocess/generate_depth.py` uses the bundled depth estimator code and
requires its model weights.

Provide a reference tree containing `<chunk>/hierarchy.hier_opt` for every
active chunk. Use independently trained H3DGS hierarchies with the same
calibration, chunk IDs, and scaffold convention. To prepare a reference from
an independent leaf, build it with `GaussianHierarchyCreator`, then run
`train_post.py` with the leaf exposure table and matching scaffold. Keep the
references in a separate directory from the reconstruction output.

## Training

Replace `DATASET`, `REFERENCES`, and `OUTPUT` with your scene, frozen reference
tree, and output directory.

```bash
python scripts/full_train.py --project_dir "DATASET" --merge_reference_chunks "REFERENCES" --output_dir "OUTPUT"
```

| Argument | Default | Stage |
| --- | ---: | --- |
| `--train_iterations` | 7000 | Scaffold and independent leaf training |
| `--joint_refine_iterations` | 3000 | Joint refinement or single-chunk post-training |
| `--post_iterations` | 4000 | Error-guided Merge post-training |

Run `python scripts/full_train.py --help` for dataset and native build path
overrides. Re-run the same command to reuse completed chunks. An interrupted
chunk restarts from its input leaf. Intermediate checkpoints remain in `OUTPUT`.

The scene hierarchy and its exposure table are written to
`OUTPUT/v2_post/merged.hier` and `OUTPUT/v2_post/exposure.json`.

## Evaluation

```bash
python render_hierarchy.py -s "DATASET/camera_calibration/aligned" -i "DATASET/camera_calibration/rectified/images" --hierarchy "OUTPUT/v2_post/merged.hier" --scaffold_file "OUTPUT/scaffold/point_cloud/iteration_7000" --out_dir "OUTPUT/renders" --eval --taus 0 3 6 15
```

Use the scaffold from the training run. If you changed `--train_iterations`,
replace `iteration_7000` with that checkpoint. Pass `--alpha_masks` with the
mask directory when evaluating a masked scene.

The script writes rendered images and a `metrics.json` file for each LOD
threshold under `OUTPUT/renders`. Metrics include PSNR, SSIM, and VGG LPIPS
on the held-out views. LPIPS loads pretrained weights on first use.
Use `--skip_lpips` to evaluate with PSNR and SSIM only.

Run the included tests with `python -m unittest discover -s tests`.

## Experimental results

The [experimental results workbook](data/experiments_data.xlsx) contains the
dataset setup, reconstruction quality, runtime and resource measurements,
cross-boundary evaluation, and ablation results reported in the paper. The
`detail` sheet contains per-view ReconcileGS metrics for the 30 SmallCity test
views at four LOD thresholds. It labels metrics recomputed from saved PNGs and
metrics recorded during evaluation in separate columns.

## Attribution and license

ReconcileGS builds on
[Hierarchical 3D Gaussians](https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/)
by Kerbl et al. and
[3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)
by Kerbl et al. The imported implementation carries the research and evaluation
terms in [LICENSE.md](LICENSE.md) and the original 3DGS license included with
[simple-knn](submodules/simple-knn/LICENSE.md). The repository's original
[MIT notice](LICENSE) applies to its MIT-licensed material. Bundled
dependencies retain their own notices and licenses.
