<h1 align="center">seascape</h1>

<p align="center">
  <em>Synthetic maritime scenes for sensor validation.</em><br>
  Multi-camera rigs · EO and LWIR · exact ground truth
</p>

<p align="center">
  <a href="https://github.com/SEA-AI/seascape/actions/workflows/ci.yml"><img src="https://github.com/SEA-AI/seascape/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://codecov.io/gh/SEA-AI/seascape"><img src="https://codecov.io/gh/SEA-AI/seascape/graph/badge.svg" alt="Coverage"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/SEA-AI/seascape" alt="License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.13-blue" alt="Python 3.13"></a>
  <a href="https://www.blender.org/"><img src="https://img.shields.io/badge/blender-5.3-orange" alt="Blender 5.3"></a>
</p>

<p align="center">
  <img src="docs/hero.jpg" alt="A ship, a buoy and a turbine under three skies, EO above LWIR, with their ground truth drawn on">
</p>

Real footage can't put a vessel at exactly 7 NM, hold the visibility constant, or show you the same ship from eight aspects. `seascape` renders maritime scenes where you choose all of that, and tells you exactly where everything was.

## Highlights

- **Ground truth by construction.** Camera extrinsics and intrinsics are known rather than estimated. Every frame comes with each target's box, mask, range and bearing, and the horizon. In an 8-bit frame, a target too faint to tell from its surroundings gets no box ([outputs](docs/outputs.md)).
- **LWIR as well as EO.** Measured seawater optical constants, a skin and foam that radiate differently from the bulk, a band-integrated sky whose clouds reflect in the sea, hulls whose parts each settle at their own heat balance, and a microbolometer model ([primer](docs/primer/README.md)).
- **Multi-sensor rigs.** Several cameras, each with its own resolution, optics and band, in one scene.
- **Sequences.** Targets and the ownship under way, ownship roll, pitch and heave, seamless loops, mp4.

> [!NOTE]
> LWIR is good enough to look at and to regression-test against, but not a radiometric reference: shadowing between unresolved wave facets is not modelled. A detection-range or contrast figure taken off a render needs review before anyone acts on it.

## Install

```bash
git clone https://github.com/SEA-AI/seascape.git
cd seascape
uv sync
uvx pre-commit install  # once, before your first commit
```

Blender ships as a Python package, so there is nothing else to install. On Linux aarch64, where PyPI has no `bpy`, `uv sync` installs it from [SEA-AI/bpy-linux-aarch64](https://github.com/SEA-AI/bpy-linux-aarch64).

Without a checkout, `uv tool install "seascape[serve] @ git+https://github.com/SEA-AI/seascape"` installs the CLI and, with `[serve]`, the [render server](docs/render-server.md); uv takes the aarch64 `bpy` from the same index. pip does not: there, add `--extra-index-url https://sea-ai.github.io/bpy-linux-aarch64/simple/`.

With Docker and an NVIDIA GPU, the image runs any seascape command, or `serve` without one. `seascape-cache` keeps assets and compiled kernels between runs:

```bash
docker run --rm --gpus all -v seascape-cache:/root/.cache/seascape -v "$PWD/out:/out" ghcr.io/sea-ai/seascape render scenarios/baseline.toml -o /out/baseline
```

## Quickstart

```bash
uv run seascape render scenarios/baseline.toml -o out/
```

```text
out/
├── bow_eo.jpg
├── bow_ir.jpg
├── calibration.json
├── labels.json
├── scenario.toml
└── blender.log
```

`seascape build` writes the `.blend` instead, to open in Blender.

`seascape recording <scenario> --publish` also logs the recording and its scenario to W&B as artifacts, showing the render live in the run; the `publish-artifacts` skill has the details.

A scenario is a TOML file, and `extends` makes a variant a diff. Tables merge; a list such as `objects` replaces the parent's list:

```toml
extends = "baseline.toml"

[sky]
hdri = "belfast_sunset"

[[objects]]
asset = "lateral_mark"
range_m = 100.0
bearing_deg = -6.0
```

<details>
<summary>Tab completion</summary>

With `seascape` on the `PATH`, add to `~/.zshrc`:

```bash
eval "$(_SEASCAPE_COMPLETE=zsh_source seascape)"
```

For bash, `bash_source` in `~/.bashrc`.

</details>

## Documentation

| | |
|---|---|
| [How seascape works](docs/primer/) | a tour for anyone new to Blender: rendering, HDR, EO and LWIR, the sea, limitations |
| [Scenarios](docs/scenarios.md) | `--set`, `extends`, skies, sequences |
| [Outputs](docs/outputs.md) | labels, LWIR radiometry, montage, panorama |
| [Matching a photo](docs/matching-a-photo.md) | recreate a real frame by scoring, not by eye |
| [Assets](docs/assets.md) | the meshes, where they come from, adding one |
| [Render server](docs/render-server.md) | render from Claude, on a shared GPU |
| [Blender MCP](docs/blender-mcp.md) | an AI agent in the open Blender scene |
| [Contributing](AGENTS.md) | checks, render tests, conventions, Blender traps |

## Licence

Apache-2.0, copyright SEA.AI GmbH. Meshes, skies and coasts carry their own licences, in `seascape/assets/assets.toml`, `seascape/assets/skies.toml` and what `seascape assets show` prints for a coast; some require attribution, which travels with any released dataset. `seascape/physics/data/water_nk.csv` is CC BY 4.0, from [Nalli et al. 2022](https://doi.org/10.6084/m9.figshare.19341533).
