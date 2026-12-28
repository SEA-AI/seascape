# Scenarios

A scenario is a TOML file describing the world, the platform, the sensors and the targets. `scenarios/baseline.toml` is the smallest one.

`--set` overrides any field for one run, as the TOML line it would be written as, presets included:

```bash
uv run seascape render scenarios/twin-pod.toml --set 'rigs.port.pitch_deg = -5'
uv run seascape render scenarios/baseline.toml --set 'outputs.samples.eo = 8' --set 'sky.sun_elevation_deg = 5'
uv run seascape render scenarios/baseline.toml --set 'rigs.bow.cameras.eo.hfov_deg = 30'   # one camera
```

A variant worth keeping is a file, and `extends` makes it a diff:

```toml
extends = "twin-pod.toml"

[rigs.port]
pitch_deg = -5.0
```

## Rigs and cameras

A rig is one installed product; a camera is its optics and its aim within the rig. Both are tables keyed by name, so `extends`, `preset` and `--set` change one of them and leave the rest; a camera's files are named `<rig>_<camera>`.

```toml
[rigs.bow]
height_m = 12.0

[rigs.bow.cameras.eo]
band = "eo"
hfov_deg = 45.0
width_px = 1920
height_px = 1080
```

A product is a preset under `seascape/config/presets/rigs/`; `scenarios/twin-pod.toml` installs two:

```toml
[rigs.port]
preset = "port"

[rigs.starboard]
preset = "starboard"
```

A table that names a preset replaces whatever it lands on, so `--set 'rigs.bow = { preset = "port" }'` turns the bow into a Pod; keys beside the `preset` still change it. Nothing else removes a rig or a camera: a scenario with fewer extends a narrower parent, as `twin-pod.toml` extends `port-pod.toml`.

Scenarios carry a `#:schema` line, so editors with a TOML language server give you key completion, inline validation and hover docs. `seascape schema > schema/scenario.json` regenerates it from the models.

### The camera itself

An EO camera can model its sensor, lens and image processing. Leave them out and you get an ideal camera: no noise, no colour mosaic, pixels that clip at white. These effects show up in png and jpg output; an exr keeps the raw light values.

```toml
[rigs.bow.cameras.eo]
preset = "basler_daa3840_ar0821"   # the sensor and its presets; the lens is yours
hfov_deg = 45.0
width_px = 1920
height_px = 1080
sensor.gain_db = 12.0
lens.vignetting = true
lens.f_number = 5.6
processing.tone = "emor"
```

An LWIR camera can carry a lens and a microbolometer: `lens.vignetting` for natural falloff, and `microbolometer` for the lens's diffraction, the pixel's aperture, its lag, its filter, its row readout and its noise. `lag_tau_s` smears a sequence's picture while the camera turns, and only then: what moves by itself stays sharp. `filter_keep` and `filter_hz` add the camera's own frame-to-frame filter to the smear. `row_readout_s` leans it, as a camera reads its rows one after another. `netd_k` sets the strength of the part that fades over `noise_tau_s`; `fixed_pattern` is the part that stays in place, as a multiple of `netd_k`. The pixel aperture is Cycles' pixel filter, so an exr carries it; the rest acts on a png or jpg.

```toml
[rigs.bow.cameras.ir]
preset = "boson_640_32deg"   # pitch, f-number, lag, row readout and noise
lens.vignetting = true
```

Each camera draws its own noise. A still, or a sequence's first frame, already carries both parts at full strength. `labels.json` records each image's `sensor`, `lens`, `processing`, `microbolometer` and `agc`.

## Randomization

Any field can be drawn instead of set: `{ uniform = [lo, hi] }` for a float, `{ triangular = [lo, mode, hi] }` for a float that clusters near `mode`, which may be a bound, `{ integer = [lo, hi] }` for a whole number, both bounds included, `{ log_uniform = [lo, hi] }` for a float spread evenly in its logarithm, `{ choice = [...] }` for one of several values, tables included. `weights` beside a choice makes it uneven: `{ choice = ["a", "b"], weights = [1, 4] }` draws `b` four times as often. A drawn table replaces the one it would merge with, so `[[sky.choice]]` picks between whole skies:

```toml
[rigs.bow]
pitch_deg = { uniform = [-3.0, 1.0] }

[[sky.choice]]
sun_elevation_deg = { uniform = [2.0, 60.0] }

[[sky.choice]]
hdri = { choice = ["belfast_sunset", "kloofendal_overcast"] }
```

An object's `range_m` can instead be `{ optical_depth = [lo, hi] }`, drawn evenly: the haze between it and the camera, so the same hull sits as deep in it at any visibility. A ray keeps exp(-depth) of its light, with a dark target keeping 5% of its contrast over `sky.visibility_km`.

A table set over a choice of tables goes into every option, so `--set sky.visibility_km=10` keeps the sky drawn and fixes only its visibility. [`scenarios/randomized.toml`](../scenarios/randomized.toml) is a fuller example.

An object's `count` makes that many (0 makes none), each drawn anew, and `heading_from = "line_of_sight"` turns its `heading_deg` from the line from the ownship to it, so 0 points away and 180 towards. [`scenarios/dataset.toml`](../scenarios/dataset.toml) draws its hulls that way.

`seed` decides every draw, and `--variants` renders consecutive seeds, each into a folder named for its seed when there are several. A seed whose hulls meet or run aground is skipped for the next:

```bash
uv run seascape render scenarios/dataset.toml --variants 8 -o out/
```

Each draw comes from a stream named for the field, so a new draw leaves the others as they were; a list item is named by its position. `labels.json` records the values drawn, under `info.scenario`.

## Places

`place` says where the scene is, and its preset brings the sky, sea and traffic typical there. A `choice` of them lets the seed pick:

```toml
place.preset = "open_sea"

[rigs.bow]
preset = "watchkeeper"
height_m = 5.0
```

Whatever the scenario sets itself, or inherits by `extends`, wins over the place, field by field; a list such as `objects` replaces the place's. So start a scenario of places afresh, not from `baseline.toml`. [`scenarios/places.toml`](../scenarios/places.toml) renders one place per seed, and `labels.json` names it under `info.scenario.place`. The places are in `seascape/config/presets/place/`.

`place.coast` puts a real coast around the ownship: a 6 km square of land, woods, buildings and piers, and the hills 15 km around it. The seed picks a shore to face, favouring built-up ones, and a spot `range_m` off it with no other land between, where every hull is clear of land and piers:

```toml
[place]
name = "portsmouth"

[place.coast]
chart = "portsmouth"
range_m = 800.0
```

The places with a coast draw a photographed sky nine times in ten, and otherwise a computed cloudless one with the sun anywhere. A scenario of your own takes the same skies with `sky.preset = "coastal_photo"` or `"coastal_clear"`. Over a place, `sky.hdri` fixes the photo in either case, and a `[[sky.choice]]` replaces the place's sky whole.

World +Y stays the ownship's bow at the start, so the sun, the wind and the objects keep their bearings from it, whichever way the shore lies. The charts are in [`seascape/assets/coasts.toml`](../seascape/assets/coasts.toml), each with its `shore`: `rock`, or `shingle` under grass, with paving in its towns. They come from OpenStreetMap, Copernicus and ESA WorldCover, whose credits `seascape assets show portsmouth` prints. Keep them with a chart and with what you make from it. Most buildings have no mapped height; theirs is drawn for their kind. A chart's `landmarks` are what a place is known by, each standing where it does: a model of its own, such as Portsmouth's Spinnaker Tower, or one grown from a few sizes, such as the Santa Marta lighthouse in Cascais or HMS Warrior in Portsmouth. A `crane` is a `mobile` harbour crane, whose boom the seed turns and lifts, or a boat `hoist`. A `boat` is a working boat at its berth: a car `ferry`, a `tug`, a `trawler` or a `potter`. Its `palms` are rows of date or fan palms, grown by the seed, such as those by the bay in Cascais. Leisure boats lie moored along the mapped pontoons, by the seed. They are part of the coast, so the labels leave them out: a coast suits a horizon model, not a boat detector.

These charts are in a private Hugging Face dataset, so the first use of one needs a login with access to it: `uvx hf auth login`, or `HF_TOKEN`.

`seascape assets survey` maps another coast from its latitude and longitude. It needs the `survey` extra:

```bash
uv run --extra survey seascape assets survey ~/coasts/felixstowe 51.955 1.305 --style british --woods broadleaf --shore shingle
```

It writes the coast's two files into the folder and prints an entry to paste into `coasts.toml`, which adds `felixstowe` to the charts. Set its `high_water_m`, how high over mean sea the tide marks its quays. The entry points at the files on this computer; to share the coast, upload both and change its URLs, then refresh the schema with `uv run seascape schema > schema/scenario.json`.

## Skies

By default the sky is Blender's Sky Texture: clear, at any sun elevation down to twilight. `sky.hdri` puts a photographed sky in its place, one of Poly Haven's pure skies listed in [`seascape/assets/skies.toml`](../seascape/assets/skies.toml), fetched into the asset cache on first use. The photo turns so its sun sits at `sun_bearing_deg`. Its elevation is the photographed one, or none where no disc shows, so a scenario with `hdri` leaves `sun_elevation_deg` out. Set `sky.sun_diffuse_fraction` to put a sun behind a photo's cloud; it then takes `sun_elevation_deg`. In EO, a photo that shows its sun's disc also casts its clouds' shadows, from `cloud_base_m`; cirrus casts none. LWIR keeps its own clear sky and takes the photo's sun and clouds, each cloud a blackbody as warm as the air at `cloud_base_m`, seen through the air under it. Its haze is the open sea's; `sky.haze_type = "rural"`, for wind off the land, hides less at the same visibility, except in fog, under 1 km, which is the same for both. `seascape assets list` labels each sky by cloud cover and sun band, such as "clear low sun"; the server's `catalog` gives them as fields. Each photo's cloud genus sets `cloud_base_m` unless the scenario does; a cirrus sky is LOWTRAN's standard cirrus and ignores it. A photo's radiance is in its own exposure, so an exr build compares only with builds of the same sky.

```bash
uv run seascape render scenarios/baseline.toml --set 'sky.hdri = "table_mountain_1"' --set 'sky.sun_bearing_deg = 20'
```

<p align="center">
  <img src="skies.jpg" alt="Every photographed sky, highest sun first, with its measured sun circled">
  <br>
  <sub>The library, highest sun first, each sun circled where <code>seascape.assets.skies</code> measures it (<a href="skies.py"><code>docs/skies.py</code></a>).</sub>
</p>

## Draught

An object floats at its asset's `draught_m` from `assets.toml`, usually loaded to its marks. Its own `draught_m` floats it lighter or deeper, within the asset's `draught_range_m`: a ship in ballast rides several metres higher, and a drifting container floats anywhere from almost dry to awash. An asset without a range, such as a moored buoy, floats only as built. A draw gives each copy its own:

```bash
uv run seascape render scenarios/baseline.toml --set 'objects = [{ asset = "bulk_carrier", range_m = 3000.0, bearing_deg = 8.0, count = 3, draught_m = { uniform = [6.38, 11.0] } }]'
```

`{ loaded = [lo, hi] }` draws how laden instead, 0 the asset's lightest and 1 its deepest, so one draw fits a choice of assets whose ranges do not overlap.

The labels' height and waterline follow the hull. In LWIR the hull takes the water's temperature only below its new waterline.

Limitation: a waterline stain stays at the asset's own waterline.

## Hull temperature

In LWIR each face of a hull takes its zone from `assets.toml` (painted hull, deck, glass, bare metal and the rest) and the temperature that zone settles at under the scenario's sun, clouds, air, sea and wind. A face turned from the sun takes only the sky's diffuse light; no part of a hull shades another. A hull given `t_k` is that one temperature instead, warmed by `sky.solar_gain_k` where the sun falls:

```bash
uv run seascape render scenarios/baseline.toml --set 'objects = [{ preset = "multipurpose_freighter", range_m = 2000.0, bearing_deg = 8.0, t_k = 300.0 }]'
```

The engine room warms funnels and engine cowls from inside, and uptakes run at the exhaust's temperature. `engine_off_min` stops the engines that many minutes before the frame, and both cool toward the air; `labels.json` records it per target. `paint_absorptance` repaints the hull, superstructure and funnel by the share of sunlight it absorbs, low for white and high for black:

```bash
uv run seascape render scenarios/baseline.toml --set 'objects = [{ preset = "multipurpose_freighter", range_m = 2000.0, bearing_deg = 8.0, engine_off_min = 30.0, paint_absorptance = 0.9 }]'
```

## Wear

`wear` lays grime, runoff streaks, a waterline stain, fouling, soot, bird droppings and faded paint over an object, a ring or a farm, from 0 as delivered to 1 heavily weathered. Edges rust on steel and scuff on anything else; steel's streaks run rust instead of grime. Fouling, weed and slime, climbs from the waterline up anything never under way: a buoy, a turbine, debris. A hull keeps only a thin film, at high wear. In LWIR rust and soot emit at their own emissivity, the stain and fouling stay at the water's temperature, and off steel grime absorbs more sun; on bare metal it also raises the emissivity. An asset whose textures already show wear is `weathered` and takes none. Grime gathers in crevices. The first worn build of an asset at each size it is fitted to bakes them into an image, cached beside the asset. Copies of one asset wear apart:

```bash
uv run seascape render scenarios/baseline.toml --set 'objects = [{ preset = "multipurpose_freighter", range_m = 2000.0, bearing_deg = 8.0, wear = 0.8 }]'
```

![A freighter as delivered and worn, in EO and LWIR](primer/wear.jpg)

## Wind turbines

`[[farms]]` stands turbines in rows, spaced in rotor diameters; one row of one is a lone turbine. Each faces `sea.wind_from_deg`. Its rotor turns clockwise seen from upwind, holding its tip-speed ratio in its hub's wind, between minimum and rated speed. Below cut-in and above cut-out it parks. Each rotor starts at an angle of its own.

```toml
[[farms]]
asset = "turbine_15mw_monopile"
range_m = 1500.0       # to the first turbine
bearing_deg = 30.0
rows = 4               # default 1
columns = 4            # turbines in a row, default 1
spacing_d = [7.0, 7.0] # along a row, then between rows
row_bearing_deg = 270.0
staggered = false      # true shifts every other row half a spacing
```

`scenarios/turbine.toml`, `scenarios/wind-farm.toml` and `scenarios/floating-farm.toml` show one turbine, a grid and a staggered floating farm. A floating turbine stands as still as one on a monopile.

## Land

`[[land]]` puts an island on the sea, or a coast when it is wider than the frame: eroded rock and boulders under a forest, its shape and trees drawn from the seed. It hides the horizon behind it; `horizon_px` in `labels.json` stays where the open sea would have it.

```toml
[[land]]
range_m = 900.0     # to the nearest its shore can be
bearing_deg = 0.0   # of its middle
width_m = 5000.0    # across the line of sight
depth_m = 500.0
height_m = 25.0     # of its summit, trees aside
tree_height_m = 15.0
tree_cover = 0.8    # of the ground clear of the spray; 0 is a bare skerry
woods = "nordic"    # pine, spruce and birch; "broadleaf" is oak, ash and hawthorn
houses = 100        # in villages by the shore
```

In LWIR the forest stays close to the air's temperature, bare rock follows the sun, and the ground under the trees stays cool. Houses give a far shore its contrast: their sunlit walls and roofs are its warmest parts. [`scenarios/archipelago.toml`](../scenarios/archipelago.toml) draws a far shore, two islands and a skerry, and [`scenarios/inshore-sentry.toml`](../scenarios/inshore-sentry.toml) sets one wooded coast before a Sentry.

Limitations: the wind and waves ignore land, so set `sea.fetch_km` for sheltered water; there are no snow or seasons, so it is always spring; `previs` does not draw it.

## Sequences

`outputs.duration_s` turns a scenario into a clip. Targets make `speed_mps` along their heading, the ownship follows `[ownship.roll]`, `[ownship.pitch]` and `[ownship.heave]`, and the waves, and the gusts that roughen them, run downwind from `sea.wind_from_deg`. `scenarios/underway.toml` has all three:

```bash
uv run seascape render scenarios/underway.toml -o out/   # out/<camera>/0000.jpg, ...
uv run seascape video out/                               # out/<camera>.mp4
```

The ownship sails too: `speed_mps` takes it along its heading and a `yaw` swing weaves it. The world is the ownship's start frame: `range_m` and `bearing_deg` are from it, so a buoy falls astern and a vessel with a `heading_deg` and `speed_mps` crosses the track:

```toml
[ownship]
asset = "zodiac"
speed_mps = 15.4

[ownship.yaw]
amplitude_deg = 8.0
period_s = 40.0
```

`seascape recording` lays the videos out as a rig's `model` records them, so it takes a rig that names one, such as the Pod in `scenarios/port-pod-loop.toml`:

```bash
uv run seascape render scenarios/port-pod-loop.toml -o out/
uv run seascape video out/
uv run seascape recording out/                           # out/recordings/<rig>/<model>_recordings_<ts>/
```

Given the scenario instead, `seascape recording` runs all three, into `scenarios/port-pod-loop/`. `--parallel`, on it or on `render`, renders each band in its own process at once; it needs one render's memory per band.

`outputs.loop = true` makes a seamless clip: every period, each wave's included, rounds to a whole fraction of `duration_s`. A looping target or ownship cannot be underway; give a target a `fishtail`, as `scenarios/fishtailing.toml` does.

Every frame has its own entry in `calibration.json` and `labels.json`, stamped with `time_s`. `seascape video` paces the frames by it, so a clip re-encodes without re-rendering. The `.blend` from `seascape build` carries the motion as keyframes. `montage` and `panorama` take stills.
