# AGENTS.md

What an agent needs that a human picks up by working here. Everything else — what the project is, how to install it, how to run it — lives in [README.md](README.md).

## The rule

**Blender does anything it can do. Code is a liability.**

Before writing a module, check whether Blender already has the feature. The sky is the Sky Texture. Depth and segmentation are render passes.

Two things are **not** Blender's, both documented so nobody helpfully puts them back.

**The long waves are geometry, the rest shading; neither is the Ocean modifier.** The waves down to `DISPLACED_MIN_M` displace the sea as Gerstner waves, diced by adaptive subdivision to `DICING_PX`, or coarser where a camera would pass `MESH_BUDGET`. They fade by the mesh's edge, never by the pixel's length along the view: at grazing views a pixel sees the front of one wave, which hides the next. What the mesh is too coarse to show of them (`Mesh.sloped`) goes to the roughness. Each pixel draws the shorter waves longer than its footprint as normals and takes the rest as roughness; in EO, where a facet could mirror the sun, part of the rest is a random tilt per cell of one specular point, so the sun glitters. In LWIR the rest's slope variance varies per cell by the spread the short waves' groups give a footprint, so rough patches read warm at grazing views. Everything the shader reads off the waves, it reads at the water's rest position, the UV map. A displaced wave occludes: a crest can hide a target, and the labels follow. Run the render checks before touching the sea shader.

**LWIR radiometry lives in numpy.** Blender has no concept of an 8–14 µm band, and its Fresnel node takes a scalar IOR where seawater emissivity needs complex IOR (n + i·k).

If a new dependency looks necessary, say why Blender or the standard library can't do it.

## The dev loop

**Code never runs inside Blender.** `seascape` builds a `.blend` in its own process; Blender opens it. The dependency between them is a file, not an import — so there is nothing to hot-reload and no module cache to defeat.

Do not add `sys.path` entries, `.pth` files, `importlib.reload`, symlinks into Blender's script directories, or an add-on wrapper to get around this. Every one of them exists to let Blender host your code, which is the thing to avoid.

The loop is `seascape build`, then reload in Blender.

To reload without losing where the user had the viewport, via MCP:

```python
import bpy
from mathutils import Matrix


def _view3d():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D":
                return next(s.region_3d for s in a.spaces if s.type == "VIEW_3D")


path = bpy.data.filepath  # or the .blend seascape just wrote
rv = _view3d()
view = Matrix(rv.view_matrix), rv.view_distance, rv.view_location.copy()
bpy.ops.wm.open_mainfile(filepath=path)
rv = _view3d()  # regions are rebuilt by open_mainfile
rv.view_matrix, rv.view_distance, rv.view_location = view
rv.update()
```

Without MCP, **File → Revert** (`bpy.ops.wm.revert_mainfile`) does the same minus the view restore. Either way, reloading discards unsaved in-memory changes, so anything hand-tweaked in Blender is lost — put it in the build code instead.

Building fresh each time is also what keeps a long-lived session from accumulating state that the next build inherits.

## Traps that fail silently

These produce wrong output with no error. They are the reason this file exists.

- **A bearing is negated only when it becomes a rotation.** Blender's +Z rotation turns a forward-facing object to port, so `angles.yaw` negates, and nothing else does. A direction is `(sin, cos)` of the bearing and `atan2(x, y)` reads one back; neither negates. The Sky Texture's `sun_rotation` is a direction, whatever its name says.
- **Wind and swell are named for where they come from; waves run the other way.** `wind_from_deg` and `swell.from_deg` are bearings of origin, and `waves` turns them by 180 once. A second turn looks right in a still.
- **A camera's bearing is not `rig yaw + camera yaw`.** In the chain `rigs.add_rigs` builds, the rig's pitch sits between the two yaws and shifts an off-axis camera's azimuth. A centre camera on a level hull is exact, which is why the sum looks right. `rigs.boresight_deg` reads the achieved bearing off `matrix_world`; `Mount.nominal_azimuth_deg` is only what the scenario asked for.
- **A glTF import sets `rotation_mode` to `QUATERNION`.** Assigning `rotation_euler` is then ignored entirely — no exception, no warning, object doesn't move. Set the mode first.
- **A slope sigma is total or per axis.** Cox & Munk's is total; a Beckmann alpha is sqrt(2) sigma per axis; `lwir.emissivity_curve` and `Sky.reflected` take sigma per axis. Swapping them is off by sqrt(2) and renders plausibly.
- **`model_copy` skips validation, and validation is what gives the air and sea their atmosphere's temperatures.** Swap `sky.atmosphere` with `model_copy` and the old profile's air and sea stay. Validate a dict instead.
- **A Math node's unlinked inputs default to 0.5.** A `MULTIPLY_ADD` chain picks up 0.5 from the first addend unless it is set to 0. Vector Math defaults to 0. Its `DOT_PRODUCT` and `LENGTH` answer on `Value`; their `Vector` output is disabled, so `outputs["Vector"]` raises and `outputs[0]` reads 0.
- **Address shader sockets by name, never by index.** `inputs["Distance"]` raises if Blender renames it; `inputs[1]` happily writes to whatever now sits in that slot.
- **Map Range's vector sockets share names with its float ones.** A name finds whichever is enabled, so `inputs["From Min"]` taken before `data_type = "FLOAT_VECTOR"` is the float socket, which the vector mode never reads. Set the data type first.
- **A shader past Cycles' SVM stack renders black.** Cycles logs `out of SVM stack space, shader "sea" too big` and draws the material black, with no exception; every `seascape` command that renders reads its log and fails. Every wave the sea draws holds stack, so more waves, headings or chains can cross the limit; the render checks build the heaviest shipped sea.
- **Objects can share a mesh datablock.** Material slots link to mesh data by default, so assigning a material to one object silently changes the other. Use `slot.link = "OBJECT"` when they must differ.
- **LWIR waves do not need `t_sea_k - t_air_k`.** A tilted facet reflects a different elevation of a sky that runs cold overhead to ambient at the horizon, so relief shows with the sea exactly at air temperature. Under a uniform ambient world it does not.
- **The engine identifier is version-dependent.** `BLENDER_EEVEE` means EEVEE Legacy on ≤4.1 and EEVEE Next on ≥5.0, with `BLENDER_EEVEE_NEXT` in between. The Sky Texture's `NISHITA` is `SINGLE_SCATTERING` on ≥5.0; `MULTIPLE_SCATTERING` is a new model.
- **Do not validate an engine against the enum.** Under the `bpy` module `render.engine` reports only `['BLENDER_EEVEE']`, on the class and the instance alike, because Cycles registers as an add-on. Assigning `CYCLES` works anyway and reads back. Assign it and let Blender raise: an identifier it does not know is a `TypeError`.
- **The far clip plane cuts in silence.** `clip_end` defaults to 1000 m, so a target at 2 km renders as sky and the boundary reads as a convincing horizon.
- **An orthographic camera sees the displaced sea as off-screen.** Cycles dices it at `offscreen_dicing_scale`, 128x coarser, and the waves render nearly flat with no warning. A probe of the sea's geometry needs a perspective camera.
- **A culled build draws only what its own cameras resolve.** `scene.build(..., cull=True)`, which `render` uses, leaves out every wave finer than the scenario's cameras can draw at their resolution. It also plants land only where they see it, or where it shades what they see, and draws a town's buildings and quays outside their frames plain. Zoom, move or add a camera afterwards, or raise its resolution, and ripples can be missing, hills bare or houses blank, in silence. Every other build keeps it all.
- **Wear is decided at import.** An asset is tagged, and in EO its materials dirtied, only when `Scenario.worn` names it as the build starts. Set `wear` on a hull afterwards, or on an asset the build imported clean, and it renders clean with no error.
- **Whitecaps are remembered only where the build's own cameras look.** A build leaves the foam pending; the first render, or `seascape build` before it saves, simulates it on grids over every frame's view and writes an image sequence a `.blend` cannot pack: to Blender's temporary folder, deleted on exit, or beside the saved `.blend` in `<name>.foam/`. A camera added or moved afterwards sees Monahan's mean cover, smooth, past the grids. A `.blend` saved any other way, or moved without its folder, reads every grid as Blender's missing-image magenta: a sheet of foam.
- **`matrix_world` is stale until the depsgraph runs.** Parent an object, move the parent, read a child's `matrix_world`, and you get where it used to be. `view_layer.update()` first (`scene.frame_set` runs the depsgraph too), or every measurement quietly describes the wrong scene.
- **An empty's `bound_box` is a point at its origin.** An import is largely empties, so measuring the extent of "everything I just imported" inflates it and the fit comes out wrong.
- **Cycles denoising is on by default and is not radiometric.** OIDN is an edge-aware image filter. On a world flat at 290.00 K it returns 282.43-293.00 K, worst at the frame border, and it breaks the R=G=B that an LWIR scene guarantees. It is off in both bands: in EO it also smooths the sea's waves.
- **An image's `colorspace_settings` must be set before its pixels, never after.** Assigning it second re-reads the buffer that is already there and leaves the image black, with no error.
- **A generated image saves as its fill colour.** Pixels set on `bpy.data.images.new` live only in memory: `save_as_mainfile` keeps the name and size, and the reopened `.blend` renders every lookup table flat, with no error. `curve_image` packs them as EXR, which keeps floats.
- **A material made after `build` is seen through clear air.** The haze is a mix `build` puts in every material it makes; `sky.haze(material)` puts it in another. In LWIR it also takes off the sky the sea's lobe would otherwise count twice.
- **The sun is the world's custom properties.** `sun_elevation`, `sun_rotation` and `aerosol_density` on `scene.world` drive the Sky Texture and the haze; one set on the node is overwritten. Set one from Python and call `world.update_tag()`, or every render after the first keeps the old sun in the haze and the sea's glint. With `sky.hdri` the world has none: the photo's turn is baked at build, and nothing set on the world moves it.
- **A surface with an Emission node is a light Cycles samples.** `emission_sampling` defaults to `AUTO`, so the haze's airlight makes every triangle of the sea a light, and each light sample runs the sea's whole shader. The frame converges to the same picture, only slower. `sky.haze` turns it off.
- **Persistent data keeps the first render's light sampling.** `build` turns it on, and a change between renders to `world.cycles.sampling_method` or `material.cycles.emission_sampling` is ignored; one to `scene.cycles.samples` applies. Set light sampling before the first render, or turn persistent data off.
- **The GPU compositor aborts the render without a GPU or `libEGL.so.1`**: exit 134, one log line. `build` puts it where Cycles renders, or on the CPU when it finds no `libEGL`; `read_factory_settings` puts it back on the GPU.
- **The compositor is the camera, and the build picks it by format.** An 8-bit EO build puts glare, blur and auto-exposure there; an exr build passes the radiance through. Switch the file format after `build` and an exr holds the look, a png the raw frame.
- **`view_settings.exposure` is part of the display transform.** A png carries it, a float EXR ignores it. Same scene, same knob, two formats, and nothing reports the difference.
- **EEVEE caps reflected world light at 10.** `world.sun_threshold` moves anything
  brighter into a sun a mirror cannot see, and `eevee.clamp_surface_indirect` clips
  what is left; a mirror reflects a world of 40 only with both at 0. LWIR radiance is
  tens of W m^-2 sr^-1, so capped hull paint reads cold. Unclamped, EEVEE still darkens
  rough reflections at grazing view: Cycles for anything a pixel value is read from.
- **`refresh_devices()` is what actually enables the GPU.** Without it
  `compute_device_type` and `scene.cycles.device` leave Cycles on the CPU, silently, at
  about the same speed. `denoising_use_gpu` changes nothing measurable at 4K. Configure
  the device once before the first render: switching mid-process pays Metal kernel
  compilation and the render comes out three times slower.
- **An FBX import sets the scene's fps to the file's own**, even with `use_anim=False`, and a fractional rate lands in `fps_base`: 29.97 is fps 30 over 1.001. Anything that sets the timeline has to run after the last import, and set both.
- **The sequencer tones its strips through the scene's view transform.** The factory AgX takes a png's white to about 195. `Standard` passes a picture through.
- **A missing strip frame encodes as black**, in silence. Check the files exist first.
- **A movie `render.filepath` without an extension gets the frame range appended**: `cam` is written as `cam0001-0300.mp4`.
- **In LWIR a rough glossy ray sees no sky.** The sea's tables already hold it, and what such a ray meets returns only its excess over it (`sky._less_sky`). A rough glossy closure on a hull reflects no sky, with no error; keep a hull's mirrors sharp.
- **A Sky Texture with its sun disc on ignores its Vector input.** The socket is disabled, so a link to it stays in the tree and changes nothing, and `inputs["Vector"]` raises. Turn the disc off to point the node anywhere but the ray.
- **The Sky Texture's `turbidity` does nothing under the scattering models.** It belongs to Preetham and Hosek-Wilkie. Haze there is `aerosol_density`. Setting the wrong one is accepted in silence and changes no pixel, which was verified by rendering both.

## Conventions

- **Degrees at the boundary, radians inside.** Config and ground truth are `*_deg`; internals are radians, converted exactly once. Degrees-versus-radians is the live bug class here.
- **Every physical number cites a source**, in a comment beside it: a published relation, or a derivation from one, or a measurement of Blender itself that a test pins. Never a constant fitted to a render. Renders of an eyeballed scene are not a physics target, and a fitted number cannot be checked by anyone reading the diff.
- **Units in field names.** `height_m`, `t_sea_k`, `range_m`. No units library.
- **Randomness comes from named substreams** off the scenario seed — `substream(seed, "sea/surface")`. Never `np.random` module functions. Named streams mean adding a component doesn't perturb an existing one.
- **Poses are functions of time.** Ground truth records a timestamp, not a frame index: sensors run at different rates, so frame *n* is not one instant.
- **Never commit a `.blend` or an asset.** `.blend` files are build artifacts; assets are fetched from `assets.toml` into a cache outside the repo. The exception is `seascape/outputs/brand/`: the logo PNGs, the Barlow Semi Condensed font and its licence.
- **Components are pydantic models; a second kind of one makes a discriminated union**, registered in one place. Not a registry dict, not entry points.
- Annotate every function signature outside tests.

## Where code goes

- **Physics imports no `bpy` and no other seascape.** A relation with a source lives in `seascape/physics`; Blender-side code only turns its values into nodes and keyframes, and its tests check the graph carries them without re-deriving.
- **One wave field**, from `Scenario.wind_waves` and `Scenario.swell_waves`.
- **Pass a `np.random.Generator`, never a seed;** the caller names the substream.
- **No Protocol or ABC before a second implementation.**

## Writing comments, docs and commits

The full guide is the `prose` skill.

- A line stays only if the reader loses something without it.
- Write comments for someone who reads the code later and never saw how it came about: say why. The history (what was tried, reviews, other PRs, "now" or "no longer") belongs in git and the PR, where it can't go stale.
- Names, types and docstrings carry units and shapes. `tools/comments.py` rejects a Python comment without a reason. A reason is one of:
  - a source: a citation with its year, a standard or a URL;
  - `Judgement:` or "by hand", beside the number it explains;
  - the full name of an existing test that pins what the comment says.
- A workaround or a limitation is no reason: fix the cause, or open an issue and link it. For what Blender or another tool forces, link its issue or docs, or name the test that pins it.
- A new suppression (`noqa`, `ty: ignore`) always fails. Fix the finding, or ignore the rule for the file in `ruff.toml` or `ty.toml` and say why there.
- Point to a value's home instead of copying it: a copied number or list goes stale.
- Commits: a Conventional Commit, an imperative subject, a body that says why.

## Engineering

The full guides are the `architecture`, `stack` and `tests` skills.

- Before writing a helper, search the standard library, installed packages and this repo for one.
- Fix the mechanism behind a symptom. A flag, special case, sleep or retry hides the cause and breaks again elsewhere.
- One home per rule or formula; delete dead code.
- Every behaviour a change adds or fixes has a test, seen to fail with the behaviour broken. Test outputs, never config literals or internals.

## Checks — run before committing

These mirror CI, which runs them all. Locally, run the linters and only the tests the change touches, such as `uv run pytest tests/test_wear.py`; leave the whole suite to CI.

```bash
uvx pre-commit run --all-files
uv run pytest
```

The linters go through `uvx` deliberately: never add them to a dependency group and never pin them, `.pre-commit-config.yaml` included.

Run `uvx pre-commit install` before the first commit in a clone; its worktrees share the hooks. Claude Code does it as a session starts, except in a project's cloud thread, which [runs no repository hooks](https://code.claude.com/docs/en/claude-projects.md#what-threads-pick-up-from-your-repositories).

The suite includes the render checks, marked `render`. Cycles takes a GPU where there is one and the CPU otherwise, as on CI. A test that probes only the sea or sky builds `scenarios/open-sea.toml`, which imports no hull.

## Working here

- **Branches:** matching prefixes (`feat/...`, `fix/...`).
- **Before handing over a PR**, run the `review-pr` skill.
- **Settle a tooling or convention question by what established projects do.** Read the config of a few popular projects facing the same trade-off, and cite them in the PR. A lint rule most of them ignore is likely noise; one they configure rather than ignore is likely a smell.
- **Attach frames** with `gh pr create --attach ./frame.png` or `gh pr edit --attach ./frame.png`: a matching body reference `![alt](./frame.png)` becomes the upload.
- Renders are cheap and settle arguments. If a change affects what the camera sees, show it.
