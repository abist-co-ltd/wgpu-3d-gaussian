# 3DGS Training Pipeline — Rust / wgpu

**English** | [日本語](README.ja.md)

A **desktop 3DGS training pipeline** implemented in Rust and wgpu.

Rendering, loss computation, gradient computation, and parameter updates all run on the GPU, without depending on CUDA or PyTorch.

It takes a COLMAP reconstruction (camera parameters and a sparse 3D point cloud) together with the captured images as input, and exports the trained Gaussians as a PLY file.

It also includes an Editor that controls training from a GUI and a Viewer that displays PLY files.

This project is based on the [3DGS research by Kerbl et al. (2023)](https://doi.org/10.1145/3592433) and is not the original authors' official implementation.

<table>
  <tr>
    <td>
      <img src="./docs/wgpu-3d-gaussian-demo.gif" width="640" alt="3DGS demo">
    </td>
  </tr>
</table>

## Features

- Gaussian initialization from COLMAP data
- Rendering and gradient computation with a differentiable GPU renderer
- Training with L1 and D-SSIM losses, Adam, and Adaptive Density Control
- GPU compute optimizations using subgroups and workgroup memory
- Reduced memory usage via streaming of training images with CPU and GPU caches
- Training parameter configuration from the CLI and GUI
- Editor with training controls, free-view preview, ground-truth comparison, and training visualization
- PLY export of trained Gaussians
- Desktop Viewer for displaying PLY files

## Requirements and current scope

- **Desktop only.** Web and mobile versions are not provided. The primary validated environment is macOS on Apple Silicon.
- A Rust toolchain and Cargo supporting **Rust edition 2024**. (Verified with Rust / Cargo 1.97.1.)
- A GPU and driver exposing wgpu's [`SUBGROUP` feature](https://docs.rs/wgpu/latest/wgpu/struct.Features.html#associatedconstant.SUBGROUP), required by the training CLI, Editor, and Viewer.
- A COLMAP dataset prepared in the layout described below. This application does not perform COLMAP SfM reconstruction or image undistortion.
- The graphics API foundation is **wgpu 30**; CUDA and PyTorch are not required for training or rendering.
- Color training supports only the SH DC component; view-dependent color training is not supported.

### Graphics backends

| OS | Backend |
|---|---|
| macOS | Metal |
| Windows | DirectX 12 |

### Windows setup

Download [DXC (DirectX Shader Compiler)](https://github.com/microsoft/DirectXShaderCompiler/releases) and add the directory containing `dxc.exe` and its DLLs to the `Path` environment variable.

Verify the setup with:

```powershell
where.exe dxc.exe
where.exe dxcompiler.dll
dxc --version
```

## Input data

Supply a COLMAP scene directory with this structure:

```text
scene/
├── images/
│   ├── image_001.jpg
│   └── ...
└── sparse/
    └── 0/
        ├── cameras.bin
        ├── images.bin
        └── points3D.bin
```

- The current training loader supports the `PINHOLE` and `SIMPLE_PINHOLE` camera models. When preparing data in COLMAP, use undistorted images with matching pinhole camera models.
- Image dimensions must match the camera metadata, and all selected training images must share the same dimensions.
- `--max-views` limits the number of training views; by default all views are loaded.
- `sparse/0` must contain a **binary COLMAP model**, not text (`.txt`) files.

## Build

Run from the repository root:

```bash
cargo build --release -p train -p viewer -p editor
```

## Train with the Editor

A desktop editor built with Rust, wgpu, and egui.

It provides training configuration, training controls, previews, and PLY export from a GUI.

```bash
cargo run --release -p editor
```

1. Enter a scene directory prepared in the layout above in **COLMAP directory**.
2. Review the training settings and the **Output PLY** destination.
3. Click **Start new** to begin training.

### Settings

As with the CLI, you can change the training step count, learning rates, D-SSIM weight, and Adaptive Density Control settings.

| Setting | Default | Description |
|---|---:|---|
| CPU image cache (images) | 4 | Number of training images cached on the CPU |
| GPU training cache (images) | 2 | Number of training images cached on the GPU |
| Resolution scale | 1.0 | Training image resolution multiplier |
| Disable debug readback (including loss) | OFF | Skip the per-step loss GPU readback |
| Seed | 42 | Random seed |
| Limit training views | OFF | Limit the number of training views |
| Output PLY | `trained.ply` | PLY output destination |
| Auto-save on completion (next run) | ON | Automatically save the PLY when training completes |

Change training settings before starting training. They cannot be changed while training is running or paused.
The auto-save setting and the output path are fixed when training starts.

If a file with the same name exists at the output destination, it is overwritten.

### Training controls

| Control | Behavior |
|---|---|
| Start new | Start a new training run |
| Pause / Resume | Pause and resume training while retaining the model, optimizer, and random-generator state |
| Stop | Stop training; the model is kept available for preview and saving |
| Save PLY | Save the current model to the specified PLY file |

The PLY stores only the trained Gaussian parameters. Training state such as the optimizer is not saved, so training cannot be resumed from a PLY.

### Viewer panel

You can inspect the Gaussians in real time during training.

| Control / setting | Description |
|---|---|
| Camera | Select the training camera to display |
| Render / GT / Difference | Show the rendered image, ground truth, or absolute RGB difference |
| Free view | Render the Gaussians from a free viewpoint |
| Reset to selected camera | Return to the selected training camera's position and orientation |
| Refresh | Manually refresh the preview |
| Steps/frame | Maximum training steps per frame |
| Preview width | Preview image width |
| Preview interval | Preview update interval in steps |
| Gain | Difference amplification factor in the Difference view |

Camera controls in Free view:

- Drag: orbit
- Shift-drag or right-drag: pan
- Scroll: zoom

GT / Difference are available when displaying from a training camera.

Preview width only changes the preview resolution. To change the training image resolution, use the Resolution scale setting.

### Training Monitor

The following information is available during training:

- Training step count and progress
- Training processing time
- Current learning rates
- Loss history
- Gaussian count history
- Average training steps/s history
- Densification and opacity reset events
- Breakdown of tracked GPU memory usage
- CPU-side training image cache status

History sampling interval changes the recording interval of the training history.

When Disable debug readback is enabled, the loss value and chart are unavailable.

Note that the GPU memory display shows the sizes of GPU resources tracked by the application, not total actual VRAM usage.

## Train with the CLI

`./data/scene` below is an **example input location**. Replace it with the directory containing your prepared COLMAP scene.

```bash
cargo run --release -p train --bin train_colmap -- ./data/scene ./output/scene
```

Example changing the training step count, log interval, and view count:

```bash
cargo run --release -p train --bin train_colmap -- ./data/scene ./output/scene --steps 5000 --log-interval 50 --max-views 20 --seed 42
```

Display all available options and their current defaults:

```bash
cargo run --release -p train --bin train_colmap -- --help
```

### CLI options

#### Training and run settings

| Option | Default | Description |
|---|---:|---|
| `--steps` | `30000` | Number of training steps |
| `--log-interval` | `100` | Log interval (the final step is always logged) |
| `--seed` | `42` | Random seed (decimal or `0x` hexadecimal) |
| `--max-views` | All | Maximum number of COLMAP training views |
| `--resolution-scale` | `1.0` | Training image resolution multiplier |
| `--cpu-cache-images` | `4` | Number of training images cached on the CPU |
| `--gpu-cache-images` | `2` | Number of training images cached on the GPU |
| `--no-debug-readback` | Disabled | Skip the per-step loss GPU readback |
| `--dssim-weight` | `0.2` | D-SSIM weight in the loss |

#### Learning rates

| Option | Default | Description |
|---|---:|---|
| `--color-lr` | `0.0025` | SH DC component learning rate |
| `--opacity-lr` | `0.05` | Opacity learning rate |
| `--position-lr` | `0.00016` | Initial position learning rate |
| `--position-lr-final` | `0.0000016` | Final position learning rate |
| `--position-lr-steps` | `30000` | Position learning-rate decay horizon |
| `--scale-lr` | `0.005` | Scale learning rate |
| `--rotation-lr` | `0.001` | Rotation learning rate |

**Note:** `--steps` and `--position-lr-steps` are independent settings. Changing the training step count does not automatically change the position learning-rate decay horizon.

#### Adaptive Density Control

| Option | Default | Description |
|---|---:|---|
| `--densify-from` | `500` | Exclusive lower step bound for densification |
| `--densify-until` | `15000` | Exclusive upper step bound for densification and opacity resets |
| `--densify-interval` | `100` | Densification interval (`0` disables) |
| `--opacity-reset-interval` | `3000` | Opacity reset interval (`0` disables) |
| `--gradient-threshold` | `0.0002` | Densification gradient threshold |
| `--percent-dense` | `0.01` | Fraction of the scene extent used to decide between clone and split |
| `--min-opacity` | `0.005` | Pruning opacity threshold |
| `--split-count` | `2` | Number of child Gaussians created per split |
| `--opacity-reset-max` | `0.01` | Opacity cap during opacity reset |

Details and defaults are also available via `--help`.

### Output files

The specified output directory is created automatically and contains:

```text
output/scene/
├── before.png   # Before training: render of the first training view
├── after.png    # After training: render of the same view
└── trained.ply  # Trained 3D Gaussians (binary little-endian PLY)
```

The PLY is a **set of 3D Gaussians, not a polygon mesh**.

The terminal logs the loss, Gaussian count, densification events, and elapsed time. With `--no-debug-readback`, loss values are not logged.

The current CLI does not provide intermediate checkpoint save/resume or automatic mesh export.

### Tuning training speed and memory usage

`--resolution-scale` changes the training image resolution. Camera intrinsics are scaled to match.

`--cpu-cache-images` and `--gpu-cache-images` adjust the number of training images cached on the CPU and GPU.

`--no-debug-readback` skips the per-step loss GPU readback and its synchronization, but loss logs become unavailable.

```bash
cargo run --release -p train --bin train_colmap -- ./data/scene ./output/scene --resolution-scale 0.5 --cpu-cache-images 4 --gpu-cache-images 2 --no-debug-readback
```

This example trains with the training image width and height each halved.

## View with the Viewer

```bash
cargo run --release -p viewer -- ./output/scene/trained.ply
```

Loads a 3DGS PLY and displays it. Camera controls match the Editor's Free view:

- Drag: orbit
- Shift-drag or right-drag: pan
- Scroll: zoom

## Repository layout

```text
apps/
├── editor/      # egui training editor
├── train/       # Training CLI and configuration
└── viewer/      # Desktop PLY viewer
crates/
├── engine/      # wgpu and application infrastructure
├── splat/       # Gaussians, cameras, PLY/COLMAP I/O
├── dataset/     # COLMAP training scene loading
└── backend/     # GPU rendering, optimizer, densification, training
```

## Acknowledgments

We thank **Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis** for their foundational work on [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/).

- [Original paper (ACM Transactions on Graphics, 2023)](https://doi.org/10.1145/3592433)
- [Original reference implementation](https://github.com/graphdeco-inria/gaussian-splatting)

The WGSL GPU radix sort implementation ports and adapts [VkRadixSort](https://github.com/MircoWerner/VkRadixSort) by Mirco Werner (MIT License). Copyright and license notices are retained in the relevant shaders.

For academic publications, please cite the original paper. Its BibTeX entry is available in the [official repository](https://github.com/graphdeco-inria/gaussian-splatting#bibtex).

## License

The original code in this project is released under the **MIT License**.

See [LICENSE](LICENSE) for details.

Third-party source code and datasets remain subject to their respective licenses and terms of use.
