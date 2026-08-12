# CUDA Streams NPP Image Processor

## Overview

This CUDA project processes a large image dataset entirely on an NVIDIA GPU. It synthesizes **256 noisy grayscale images** with **512 x 512 pixels each** by default - 67,108,864 pixels total - satisfying the course requirement for hundreds of small inputs without an external download.

Each image is processed using one NPP GPU image-processing operation: a 5 x 5 box filter. The filter smooths noise while preserving the image structure. Four non-blocking CUDA streams enqueue asynchronous host-to-device copy, the NPP filter call, and device-to-host copy for their assigned image batches.

## Code organization

`bin/` contains the compiled executable produced by CMake. It is intentionally empty in source control.

`data/` contains small example data and run results. The program writes input and filtered PGM images into `data/results/`.
This directory is intentionally tracked by Git so the generated images can serve
as proof of GPU execution for the assignment.

`lib/` is reserved for project-local libraries. The current project uses only CUDA Toolkit libraries, so it is intentionally empty.

`include/` contains the public interfaces for options, image synthesis, and NPP processing.

`src/` separates application orchestration (`main.cpp`), argument parsing (`options.cpp`), deterministic image synthesis (`image_data.cpp`), and NPP CUDA-stream processing (`npp_image_processor.cpp`).

`INSTALL` contains setup and build instructions. `CMakeLists.txt` provides the automated build. `run.sh` is a Linux/macOS convenience runner.

## Quick start

Requirements: NVIDIA GPU, NVIDIA CUDA Toolkit 12.x (or a compatible version), and CMake 3.24+.

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
bash run.sh
```

Use Git Bash or WSL on Windows to run `run.sh`. You can pass project options through the script:

```bash
bash run.sh --images 16 --width 256 --height 256 --streams 2
```

Quick smoke test:

```bash
bash run.sh --images 16 --width 256 --height 256 --streams 2
```

All runs write `input_0000.pgm` and `filtered_0000.pgm` to the hardcoded
`data/results/` directory. PGM is a standard grayscale image format that can
be opened in many image viewers or converted to PNG with ImageMagick.

## Evidence for peer review

After a successful full run, commit:

- `data/results/input_0000.pgm` - one generated noisy input image.
- `data/results/filtered_0000.pgm` - its GPU-filtered version.
- terminal output, captured with `bash run.sh | Tee-Object execution-log.txt`.

Do not add `data/results/` to `.gitignore`; these files are part of the
submission evidence.

## Short description for submission

CUDA Streams NPP Image Processor synthesizes hundreds of noisy grayscale images and smooths them with the NVIDIA Performance Primitives (NPP) 5 x 5 box-filter operation. Four non-blocking CUDA streams asynchronously pipeline data transfers and GPU work; there is no CPU-only fallback.
