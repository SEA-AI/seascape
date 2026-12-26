"""A TOML loader that never guesses.

A scenario is a TOML file. Two forms of reuse, both resolved here:

- `extends = "baseline.toml"` at the top level, for a variant that is a diff.
- `preset = "pod"` inside a block, next to the overrides it applies to.

Rules:

1. `preset` is a key inside its block, so there are no precedence rules between
   parents.
2. Syntax decides what a name is. A bare name is a preset shipped under `presets/`,
   anything with `/` or ending in `.toml` is a path relative to the including file.
   Never try one form and fall back to the other.
3. Tables merge, everything else replaces. A list, or a table naming a preset, is
   replaced whole.

Any field can instead be a draw, a table named for one of `draws.DRAWS` such as
`{ uniform = [lo, hi] }`, resolved after both forms of reuse and before validation.
"""

import tomllib
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import tomli_w

from seascape import assets
from seascape.config.draws import (
    DRAWS,
    Choice,
    Loaded,
    OpticalDepth,
    kind,
    substream,
)
from seascape.config.objects import MAX_HULLS
from seascape.config.scenario import Scenario
from seascape.config.world import Sky

PRESETS = Path(__file__).parent / "presets"


def _is_draw(node: Any) -> bool:
    return kind(node) is not None


def _is_table(node: Any) -> bool:
    return isinstance(node, dict) and not _is_draw(node)


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    return base | {
        key: _merge_value(base.get(key), value) for key, value in over.items()
    }


def _merge_value(base: Any, over: Any) -> Any:
    """Two tables merge, and a table over a choice of tables merges into each option;
    anything else, a draw or a table naming a preset included, replaces outright.
    """
    if not _is_table(over) or "preset" in over:
        return over
    if _is_table(base):
        return _merge(base, over)
    options = base.get("choice") if _is_draw(base) else None
    if isinstance(options, list) and all(_is_table(option) for option in options):
        # The choice's own fields, its weights, stay with the choice.
        own = {k: v for k, v in over.items() if k in Choice.model_fields}
        rest = {k: v for k, v in over.items() if k not in own}
        return base | own | {"choice": [_merge(option, rest) for option in options]}
    return over


def _include_path(name: Any, base: Path | None, block: str | None = None) -> Path:
    """Resolve rule 2. `block` is the preset directory; None allows only a path, and a
    `base` of None allows none.
    """
    if not isinstance(name, str):
        raise ValueError(f"include must be a string, got {name!r}")
    if "/" in name or name.endswith(".toml"):
        if base is None:
            raise ValueError(f"{name!r} must be a preset name, not a path")
        return base / name
    if block is None:
        raise ValueError(f"{name!r} must be a path: it needs a '/' or a '.toml' suffix")
    path = PRESETS / block / f"{name}.toml"
    # A table named `../..` would lift the preset out of PRESETS.
    if not path.resolve().is_relative_to(PRESETS.resolve()):
        raise ValueError(f"{block!r} is not a preset directory")
    return path


# Tables of named entries: an entry's preset is one of its table's, never of its name.
_KEYED = {"rigs", "cameras", "videos"}


def _expand(
    node: Any,
    block: str | None,
    base: Path | None,
    chain: tuple[Path, ...],
    keyed: bool = False,
) -> Any:
    """Resolve every `preset` key in the tree, outermost first: a block's own nested
    presets must still name themselves to replace what its preset holds there.
    """
    if isinstance(node, list):
        return [_expand(item, block, base, chain, keyed) for item in node]
    if not isinstance(node, dict):
        return node
    # A draw holds a list of options; an entry by a draw's name would read as one.
    if keyed and (
        named := [k for k in node if k in DRAWS and not isinstance(node[k], list)]
    ):
        raise ValueError(f"{named[0]!r} is a draw, not a name: rename it")
    # A draw's options are presets of the field it sits on, never of `choice`.
    if _is_draw(node):
        return {key: _expand(v, block, base, chain, keyed) for key, v in node.items()}
    if keyed:
        return {key: _expand(v, block, base, chain) for key, v in node.items()}
    if (name := node.get("preset")) is not None:
        own = {key: value for key, value in node.items() if key != "preset"}
        node = _merge(_read(_include_path(name, base, block), chain), own)
    return {
        key: _expand(value, key, base, chain, key in _KEYED)
        for key, value in node.items()
    }


def _read(path: Path, chain: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in chain:
        cycle = " -> ".join(str(p) for p in (*chain, path))
        raise ValueError(f"circular include: {cycle}")
    chain = (*chain, path)

    with path.open("rb") as handle:  # TOML is UTF-8 by spec, so never read_text
        data = tomllib.load(handle)

    if (parent := data.pop("extends", None)) is not None:
        data = _merge(_read(_include_path(parent, path.parent), chain), data)
    return _expand(data, None, path.parent, chain)


_SHARED = {"sensor", "lens", "processing"}


def _per_rig(path: str) -> str:
    """A rig's cameras share one sensor, lens and ISP setting: their draws skip the
    camera's name and every pick above it, under a name `Name` refuses a camera.
    """
    parts = path.split("/")
    for i, part in enumerate(parts):
        head = [p for p in parts[:i] if p != "choice"]
        if (
            part in _SHARED
            and head[:2] == ["draw", "rigs"]
            and head[3:4] == ["cameras"]
            and len(head) == 5
        ):
            return "/".join([*head[:3], "cameras:shared", *parts[i:]])
    return path


def _draw(node: Any, seed: int, path: str) -> Any:
    """Replace every draw in the tree by a value from a substream named for where it
    sits, `draw/sky/visibility_km`.
    """
    if isinstance(node, list):
        return [_draw(item, seed, f"{path}/{i}") for i, item in enumerate(node)]
    if not isinstance(node, dict):
        return node
    if (name := kind(node)) is not None:
        rng = substream(seed, _per_rig(path))
        value = DRAWS[name].model_validate(node).draw(rng)
        # A chosen draw on the pick's own substream would replay the pick's state.
        return _draw(value, seed, f"{path}/{name}" if _is_draw(value) else path)
    return {key: _draw(value, seed, f"{path}/{key}") for key, value in node.items()}


def _spaced(spec: dict[str, Any], k: int) -> dict[str, Any]:
    """Copy `k` of an `[[objects]]` entry as an entry of its own, `k` spacings
    clockwise of the entry's bearing.
    """
    out = {key: v for key, v in spec.items() if key != "spacing_deg"} | {"count": 1}
    if step := spec.get("spacing_deg"):
        out["bearing_deg"] = out["bearing_deg"] + k * step
    return out


def _copies(objects: list[Any], seed: int, sky: Any) -> list[Any]:
    """Each entry `count` times, `spacing_deg` apart, every copy drawn from a
    substream of its own.
    """
    out = []
    hulls = 0
    for i, spec in enumerate(objects):
        if not isinstance(spec, dict):
            out.append(spec)  # validation names what it should have been
            continue
        path = f"draw/objects/{i}"
        count = _draw(spec.get("count", 1), seed, f"{path}/count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(
                f"objects[{i}]: count must be a whole number from 0, not {count}"
            )
        hulls += count
        if hulls > MAX_HULLS:
            raise ValueError(f"objects: at most {MAX_HULLS} hulls in all")
        if count > 1 and "orbit" in spec:
            raise ValueError(f"objects[{i}]: an orbit spaces its hulls by orbit.count")
        # A drawn step would differ per copy, and one with no bearing has nothing
        # to step from.
        step = spec.get("spacing_deg")
        if step and (_is_draw(step) or "bearing_deg" not in spec):
            raise ValueError(
                f"objects[{i}]: spacing_deg is a fixed step from a bearing_deg"
            )
        for k in range(count):
            copy = _draw(spec, seed, f"{path}/{k}")
            if not isinstance(copy, dict):
                out.append(copy)  # pydantic reports a copy that is not a table
                continue
            # A pick's count would come after the copies were made.
            if _is_draw(spec) and copy.get("count", 1) != 1:
                raise ValueError(f"objects[{i}]: a drawn object cannot carry a count")
            out.append(
                _spaced(copy, k)
                | _range_m(copy, seed, f"{path}/{k}/range_m", sky, i)
                # Past the substream a drawn `draught_m` picked its value on.
                | _draught_m(copy, seed, f"{path}/{k}/draught_m/loaded")
            )
    return out


def _outcomes(node: Any) -> list[Any]:
    """Every value a field can take: through a choice, each option it can draw;
    anything else as it stands.
    """
    if kind(node) != "choice":
        return [node]
    options = Choice.model_validate(node).possible()
    return [value for option in options for value in _outcomes(option)]


def _draught_span_m(draught: Any) -> tuple[float, float] | None:
    """The lightest and deepest a draught can be, through every value a choice can
    draw. None, the asset's own draught, bounds nothing, nor does anything validation
    refuses anyway; a draught of nothing else is None.
    """
    spans = []
    for value in _outcomes(draught):
        if (name := kind(value)) is not None:
            drawn = DRAWS[name].model_validate(value)
            assert not isinstance(drawn, Choice)  # `_outcomes` opened every choice
            spans.append(drawn.bounds())
        elif isinstance(value, int | float) and not isinstance(value, bool):
            spans.append((value, value))
    if not spans:
        return None
    return min(low for low, _ in spans), max(high for _, high in spans)


def _draughts_fit(spec: Any, where: str) -> None:
    """Refuse a draught that can leave its asset's range, whatever the seed, for
    every object a choice can make and every asset that object can be. Each copy
    checks only what its seed drew.
    """
    for entry in _outcomes(spec):
        if not isinstance(entry, dict):
            continue
        span_m = _draught_span_m(entry.get("draught_m"))
        laden = any(map(_is_loaded, _outcomes(entry.get("draught_m"))))
        if span_m is None and not laden:
            continue
        for named in _outcomes(entry.get("asset")):
            asset = assets.manifest().get(named) if isinstance(named, str) else None
            if asset is None:
                continue  # validation names the asset
            if asset.draught_range_m is None:
                raise ValueError(f"{where}: {named} has no draught_range_m")
            if span_m is None:
                continue  # a load fits any range
            low_m, high_m = span_m
            lightest_m, deepest_m = asset.draught_range_m
            if low_m < lightest_m or high_m > deepest_m:
                raise ValueError(
                    f"{where}: draught_m can be {low_m}-{high_m}, outside "
                    f"{named}'s draught_range_m {asset.draught_range_m}"
                )


def _range_m(
    copy: dict[str, Any], seed: int, path: str, sky: Any, i: int
) -> dict[str, Any]:
    """The copy's range by optical depth, in metres through the drawn sky's haze.
    Drawn here so an earlier entry's count leaves it be.
    """
    depth = copy.get("range_m")
    if not (isinstance(depth, dict) and "optical_depth" in depth):
        return {}
    bounds = OpticalDepth.model_validate(depth).optical_depth
    extinction_per_m = Sky.model_validate(sky or {}).extinction_per_m
    if not extinction_per_m:
        raise ValueError(f"objects[{i}]: optical_depth needs sky.visibility_km")
    return {"range_m": substream(seed, path).uniform(*bounds) / extinction_per_m}


def _is_loaded(draught: Any) -> bool:
    return isinstance(draught, dict) and "loaded" in draught


def _draught_m(copy: dict[str, Any], seed: int, path: str) -> dict[str, Any]:
    """The copy's draught by load, through the range of the asset it drew."""
    if not _is_loaded(draught := copy.get("draught_m")):
        return {}
    named = copy.get("asset")
    asset = assets.manifest().get(named) if isinstance(named, str) else None
    if asset is None or asset.draught_range_m is None:
        return {}  # validation names the asset; `_draughts_fit` refused no range
    lightest_m, deepest_m = asset.draught_range_m
    fraction = substream(seed, path).uniform(*Loaded.model_validate(draught).loaded)
    return {"draught_m": lightest_m + fraction * (deepest_m - lightest_m)}


def resolve(
    path: str | Path,
    overrides: Iterable[str | Mapping[str, Any]] = (),
    *,
    files: bool = True,
) -> dict[str, Any]:
    """Read a scenario TOML, resolving `extends` and `preset`; no field is drawn.

    Each override, a TOML assignment such as `rigs.bow.pitch_deg = -5` or the table it
    parses to, merges over the file and resolves as if it were a line in it. With
    `files` False a `preset` in an override may name only a preset, never a file:
    a path would read any TOML on the host.
    """
    path = Path(path)
    data = _read(path)
    base = path.parent if files else None
    for override in overrides:
        table = tomllib.loads(override) if isinstance(override, str) else dict(override)
        data = _expand(_merge(data, table), None, base, ())
    return data


def instantiate(tree: dict[str, Any], seed: int | None = None) -> Scenario:
    """Draw every random field of a `resolve`d scenario from `seed`, the tree's own
    when None, and validate it. The tree is left as it was, for the next seed.
    """
    data = dict(tree)
    if seed is not None:
        data["seed"] = seed
    seed = data.get("seed", Scenario.model_fields["seed"].default)
    if isinstance(seed, dict):
        raise ValueError("seed cannot be drawn: it seeds the draws")
    # numpy would raise TypeError, which escapes the CLI as a traceback.
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a whole number from 0, not {seed!r}")
    # The sky first: a range by optical depth needs its haze. `draw/sky` is the path
    # the whole tree's draw gives it, so its values do not change.
    if "sky" in data:
        data["sky"] = _draw(data["sky"], seed, "draw/sky")
    # Every list a drawn `objects` can be, so no seed decides what is checked.
    for option in _outcomes(data.get("objects")):
        if isinstance(option, list):
            for i, spec in enumerate(option):
                _draughts_fit(spec, f"objects[{i}]")
    _draughts_fit(data.get("ownship"), "ownship")
    # `draw/ownship` is the path the whole tree's draw gives it, as for the sky.
    if isinstance(ownship := _draw(data.get("ownship"), seed, "draw/ownship"), dict):
        path = "draw/ownship/draught_m/loaded"
        data["ownship"] = ownship | _draught_m(ownship, seed, path)
    if isinstance(objects := data.get("objects"), list):
        data["objects"] = _copies(objects, seed, data.get("sky"))
    return Scenario.model_validate(_draw(data, seed, "draw"))


def dump(tree: Mapping[str, Any], path: Path) -> None:
    """Write a `resolve`d tree as TOML that loads to the same scenario, free of the
    files it came from.
    """
    with path.open("wb") as toml:  # TOML is UTF-8 whatever the locale
        tomli_w.dump(tree, toml)


def load(
    path: str | Path,
    overrides: Iterable[str | Mapping[str, Any]] = (),
    *,
    files: bool = True,
) -> Scenario:
    """`resolve` a scenario TOML, then `instantiate` it from its own seed."""
    return instantiate(resolve(path, overrides, files=files))


# Judgement: enough redraws that a variant rarely runs out of seeds.
# Seeds `render --variants` tries per variant before it gives up.
TRIES_PER_VARIANT = 10


def seeds(first: int, variants: int) -> range:
    """Every seed `render --variants` may try, in order; a lone variant is never
    replaced.
    """
    return range(first, first + (1 if variants == 1 else TRIES_PER_VARIANT * variants))


def _refs(node: Any) -> Iterator[str]:
    if isinstance(node, dict):
        if "$ref" in node:
            yield node["$ref"]
        for value in node.values():
            yield from _refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _refs(value)


def schema_sections() -> dict[str, str]:
    """Each top-level field of the scenario's schema, with what it describes."""
    schema = json_schema()
    described = {}
    for name, spec in schema["properties"].items():
        # A model-typed field has no description of its own; its model's is the doc.
        first = next(_refs(spec), "").removeprefix("#/$defs/")
        described[name] = spec.get("description") or schema["$defs"].get(first, {}).get(
            "description", ""
        )
    return described


def schema_section(name: str) -> dict[str, Any]:
    """One top-level field of the scenario's schema, with the definitions it reaches.

    Raises:
        KeyError: No such field.
    """
    schema = json_schema()
    spec = schema["properties"][name]
    reached: dict[str, Any] = {}
    pending = [spec]
    while pending:
        for ref in _refs(pending.pop()):
            key = ref.removeprefix("#/$defs/")
            if key not in reached:
                reached[key] = schema["$defs"][key]
                pending.append(reached[key])
    return {"properties": {name: spec}, "$defs": reached}


def json_schema() -> dict[str, Any]:
    """The scenario's JSON schema, in which any field can be a draw."""
    schema = Scenario.model_json_schema()
    draws = [{"$ref": f"#/$defs/{model.__name__}"} for model in DRAWS.values()]
    for model in (schema, *schema["$defs"].values()):
        for name, spec in model.get("properties", {}).items():
            if model is schema and name == "seed":
                continue  # `load` refuses a drawn seed
            # Outside the anyOf, where an editor finds the hover doc.
            outer = {
                k: spec.pop(k) for k in ("title", "description", "default") if k in spec
            }
            values = spec.pop("anyOf", None) or [spec]
            model["properties"][name] = {**outer, "anyOf": [*values, *draws]}
    for model in DRAWS.values():
        schema["$defs"][model.__name__] = model.model_json_schema()
    schema["$defs"]["OpticalDepth"] = OpticalDepth.model_json_schema()
    schema["$defs"]["Object"]["properties"]["range_m"]["anyOf"].append(
        {"$ref": "#/$defs/OpticalDepth"}
    )
    schema["$defs"]["Loaded"] = Loaded.model_json_schema()
    for model in ("Object", "Ownship"):
        schema["$defs"][model]["properties"]["draught_m"]["anyOf"].append(
            {"$ref": "#/$defs/Loaded"}
        )
    return schema
