"""Draws a real coast from open map data, into the two files `coasts.load` reads.

`map.npz` holds only what OpenStreetMap says and `terrain.npz` only what the satellites
do, as each has its own licence.
"""

import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Sequence
from http import HTTPStatus
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
import rasterio
import tomli_w
from rasterio.errors import RasterioIOError
from rasterio.features import rasterize
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject, transform, transform_bounds
from shapely.geometry import LinearRing, LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, substring, unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

from seascape import atomic
from seascape.assets import digest
from seascape.physics.buildings import RAMPART_M, STOREY_M, Kind, Style
from seascape.physics.coasts import BUILT, NONE, TREES
from seascape.physics.terrain import Shore
from seascape.physics.trees import WoodsName

# Open to any project, without a rate limit:
# https://wiki.openstreetmap.org/wiki/Overpass_API#Public_Overpass_API_instances.
OVERPASS = "https://overpass.private.coffee/api/interpreter"
# https://registry.opendata.aws/copernicus-dem and
# https://registry.opendata.aws/esa-worldcover-vito.
DEM_TILE_DEG, COVER_TILE_DEG = 1, 3
DEM = (
    "https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_{lat}_00_{lon}"
    "_00_DEM/Copernicus_DSM_COG_10_{lat}_00_{lon}_00_DEM.tif"
)
COVER = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{lat}{lon}_Map.tif"
)
DEGREES = "EPSG:4326"
TIMEOUT_S = 180
# Its answers when every slot is taken:
# https://dev.overpass-api.de/overpass-doc/en/preface/commons.html.
BUSY = (HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.GATEWAY_TIMEOUT)
WAITS_S = (5, 15, 30, 60, 120)

# Judgement: a harbour with what stands behind it, and the hills a boat sees past it.
HALF_M, FAR_HALF_M = 3000.0, 15000.0
# Judgement: a narrow quay is a few cells wide.
CELL_M, NEAR_CELL_M, FAR_CELL_M = 4.0, 10.0, 60.0
# Judgement: water smaller than this inland is left out; no boat reaches it.
POND_M2 = 6e4
WATERWAYS = ("riverbank", "dock")
# Judgement: decks mapped as a line, and how wide each is.
DECKS_M = {"pier": 2.4, "quay": 8.0, "breakwater": 8.0, "groyne": 8.0}
TOWERS = (
    "tower",
    "lighthouse",
    "chimney",
    "water_tower",
    "storage_tank",
    "silo",
    "gasometer",
)
# Judgement: a lighthouse mapped as a point; much thinner and it vanishes far off.
TOWER_RADIUS_M = 2.0
CHURCHES = ("church", "cathedral", "chapel")
HOUSES = (
    "house",
    "detached",
    "semidetached_house",
    "terrace",
    "cabin",
    "farm",
    "bungalow",
)
SHEDS = (
    "industrial",
    "warehouse",
    "hangar",
    "boathouse",
    "shed",
    "retail",
    "garage",
    "garages",
    "hut",
    "kiosk",
    "carport",
)
# Judgement: with no use mapped, plans under these are a shed and a house. Larger
# limits put a pitched roof on blocks of flats.
SHED_M2, HOUSE_M2 = 35.0, 130.0
# Judgement: smaller plans and corners than these never show.
PLAN_M2, CORNER_M = 8.0, 0.2
# Judgement: of https://wiki.openstreetmap.org/wiki/Key:castle_type, what has ramparts
# in Europe. Most of the rest are palaces and manors.
FORTIFIED, CASTLES = ("fort", "citywalls", "city_gate"), ("defensive", "fortress")
# Judgement: a town wall is built in lengths, each level, that step down a slope.
LENGTH_M = 24.0
# Judgement: read by eye off harbour photos of Bergenhus, whose wall holds up its
# ground: 2 m of it stand clear.
RETAINED_M = 2.0
# Judgement: rounder than a hexagon, by its area over that of a circle as long round.
ROUND = 0.92
# Judgement: half a metre; two outlines of one wall lie closer than twice this.
SLIVER_M = 0.5
# Judgement: at this IoU with walls within 2 * SLIVER_M, one building twice; lower
# merges neighbours, higher keeps both copies.
SAME_OUTLINE = 0.8
# test_a_church_or_fort_drawn_in_parts_stays_whole
WHOLE = ("church", "fort")
HEIGHTS = ("height", "roof:height", "building:levels")
FEET = ("min_height", "building:min_level")
TAGS = {
    "use": "building",
    "levels": "building:levels",
    "roof_shape": "roof:shape",
    "roof_levels": "roof:levels",
    "material": "building:material",
    "colour": "building:colour",
    "roof_colour": "roof:colour",
    "roof_material": "roof:material",
}

type Item = dict[str, Any]
"""An element of Overpass's JSON, with its geometry."""


def _frame(lat_deg: float, lon_deg: float) -> str:
    """The chart's frame: metres east and north of its middle."""
    return f"+proj=aeqd +lat_0={lat_deg} +lon_0={lon_deg} +ellps=WGS84"


def _cells(half_m: float, cell_m: float) -> tuple[int, int]:
    """A square grid's shape."""
    cells = round(2 * half_m / cell_m)
    return cells, cells


def _rows(half_m: float, cell_m: float) -> Affine:
    """A square's raster, whose rows run south and columns east."""
    return from_origin(-half_m, half_m, cell_m, cell_m)


def _raster_to_xy(raster: np.ndarray) -> np.ndarray:
    """(X, Y), x east and y north, of such a raster."""
    return raster[::-1].T


def _bounds_deg(
    lat_deg: float, lon_deg: float, half_m: float
) -> tuple[float, float, float, float]:
    """West, south, east and north of a square about the middle."""
    square_m = (-half_m, -half_m, half_m, half_m)
    return transform_bounds(_frame(lat_deg, lon_deg), DEGREES, *square_m)


def ask(lat_deg: float, lon_deg: float) -> list[Item]:
    """What OpenStreetMap draws within the square."""
    west, south, east, north = _bounds_deg(lat_deg, lon_deg, HALF_M)
    around = f"{south},{west},{north},{east}"
    docks = "|".join(WATERWAYS)
    made = "|".join([*DECKS_M, *TOWERS])
    held = "|".join([*FORTIFIED, "castle"])
    query = f"""[out:json][timeout:{TIMEOUT_S}][bbox:{around}];(
        way[natural=coastline]; wr[natural=water]; wr[waterway~"^({docks})$"];
        wr[building]; wr["building:part"]; nwr[man_made~"^({made})$"];
        way[barrier=city_wall]; wr[historic~"^({held})$"];
    );out geom;"""
    request = urllib.request.Request(
        OVERPASS,
        urllib.parse.urlencode({"data": query}).encode(),
        {"User-Agent": "python-map-fetch/1.0"},
    )
    for wait_s in (*WAITS_S, None):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                answer = json.load(response)
            break
        except urllib.error.HTTPError as error:
            if error.code not in BUSY or wait_s is None:
                raise
        time.sleep(wait_s)
    # A query that runs out of time or memory answers 200 with what it had:
    # https://wiki.openstreetmap.org/wiki/Overpass_API/Overpass_QL#Settings.
    if "remark" in answer:
        raise OSError(f"{OVERPASS}: {answer['remark']}")
    return answer["elements"]


def _polygons(shape: BaseGeometry) -> list[Polygon]:
    parts = getattr(shape, "geoms", [shape])
    return [p for p in parts if isinstance(p, Polygon) and not p.is_empty]


class _Plan:
    """The map's elements in the chart's metres."""

    def __init__(self, items: Iterable[Item], lat_deg: float, lon_deg: float) -> None:
        self.items = [(item, item.get("tags", {})) for item in items]
        self._frame = _frame(lat_deg, lon_deg)

    def points(self, points: Sequence[dict[str, float]]) -> np.ndarray:
        """`points` as (N, 2)."""
        lon, lat = [p["lon"] for p in points], [p["lat"] for p in points]
        return np.array(transform(DEGREES, self._frame, lon, lat)).T

    def line(self, way: Item) -> LineString:
        """A way or a relation's member, empty with fewer than two points."""
        points = way.get("geometry", [])
        return LineString(self.points(points) if len(points) > 1 else [])

    def _rings(self, item: Item, role: str) -> BaseGeometry:
        parts = [
            self.line(member)
            for member in item["members"]
            if member["type"] == "way" and (member["role"] or "outer") == role
        ]
        return unary_union(list(polygonize(unary_union(parts))))

    def area(self, item: Item) -> BaseGeometry:
        """What a closed way or a relation covers, empty for anything else."""
        if item["type"] == "relation":
            return self._rings(item, "outer").difference(self._rings(item, "inner"))
        points = item.get("geometry", [])
        if len(points) < 4 or points[0] != points[-1]:
            return Polygon()
        return make_valid(Polygon(self.points(points)))


SQUARE = box(-HALF_M, -HALF_M, HALF_M, HALF_M)


def _dry(shores: Sequence[LineString]) -> list[Polygon]:
    """The square's faces that lie left of the shores that bound them:
    https://wiki.openstreetmap.org/wiki/Tag:natural%3Dcoastline.
    """
    cuts = [shore.intersection(SQUARE) for shore in shores]
    faces = list(polygonize(unary_union([*cuts, SQUARE.exterior])))
    tree, votes_m = STRtree(faces), np.zeros(len(faces))
    for a, b in (ends for shore in shores for ends in pairwise(shore.coords)):
        within = LineString([a, b]).intersection(SQUARE)
        if within.length == 0.0:
            continue
        middle, along = np.array(within.centroid.coords[0]), np.subtract(b, a)
        # By hand: beside the line, nearer than any other shore.
        left = np.array([-along[1], along[0]]) / np.hypot(*along) * 0.3
        for side in (1, -1):
            hits = tree.query(Point(middle + side * left), "within")
            votes_m[hits] += side * within.length
    return [face for face, vote in zip(faces, votes_m, strict=True) if vote > 0]


def _land(plan: _Plan) -> np.ndarray:
    """(X, Y), the cells that are land."""
    shores = [
        line
        for item, tags in plan.items
        if tags.get("natural") == "coastline" and (line := plan.line(item))
    ]
    if not any(shore.intersects(SQUARE) for shore in shores):
        raise ValueError(f"no coastline within {HALF_M:.0f} m of the middle")
    waters = [
        plan.area(item)
        for item, tags in plan.items
        if tags.get("natural") == "water" or tags.get("waterway") in WATERWAYS
    ]
    shapes = [(face, 1) for face in _dry(shores)]
    shapes += [(water, 0) for water in waters if not water.is_empty]
    land = _raster_to_xy(
        rasterize(shapes, _cells(HALF_M, CELL_M), transform=_rows(HALF_M, CELL_M))
    )
    _, label, stats, _ = cv2.connectedComponentsWithStats(
        1 - land.astype(np.uint8), connectivity=4
    )
    small = stats[:, cv2.CC_STAT_AREA] * CELL_M**2 < POND_M2
    # Water at the square's edge may be the sea's:
    # test_water_cut_off_by_the_square_s_edge_stays.
    small[np.concatenate([label[[0, -1]].ravel(), label[:, [0, -1]].ravel()])] = False
    return (land == 1) | small[label.astype(np.intp)]


def _metres(text: str) -> float:
    """NaN for another unit, such as feet, and for what is no number."""
    said = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*m?\s*", text)
    return float(said[1].replace(",", ".")) if said else math.nan


def _height_m(tags: dict[str, str]) -> float:
    """Of the walls. A mapped `height` takes in the roof, and storeys don't:
    https://wiki.openstreetmap.org/wiki/Simple_3D_Buildings.
    """
    known, roof_m = (_metres(tags.get(tag, "")) for tag in ("height", "roof:height"))
    if known > 0:
        return known - roof_m if roof_m < known else known
    storeys = _metres(tags.get("building:levels", ""))
    if math.isnan(storeys) and tags.get("barrier") == "retaining_wall":
        return RETAINED_M
    return storeys * STOREY_M


def _foot_m(tags: dict[str, str]) -> float:
    """How high over the ground a part starts, 0 where nothing says."""
    known = _metres(tags.get("min_height", ""))
    if math.isnan(known):
        known = _metres(tags.get("building:min_level", "")) * STOREY_M
    return float(np.nan_to_num(known))


def _raised(tags: dict[str, str]) -> bool:
    """Whether a part starts over the ground, and not on a plinth."""
    return _foot_m(tags) >= STOREY_M


def _fortified(tags: dict[str, str]) -> bool:
    return (
        tags.get("barrier") == "city_wall"
        or tags.get("historic") in FORTIFIED
        or tags.get("castle_type") in CASTLES
    )


def _stone(tags: dict[str, str], shape: Polygon) -> bool:
    """Whether a building is a work of defence: said to be, or for want of any use, a
    wall or a round tower.
    """
    turns = 4 * math.pi * shape.area / shape.length**2
    tower = tags.get("building:material") == "stone" and turns > ROUND
    vague = tags["building"] == "yes" and "castle_type" not in tags
    guessed = vague and (tower or tags.get("barrier") == "wall")
    return _fortified(tags) or guessed


def _kind(tags: dict[str, str], shape: Polygon) -> Kind:
    use, area_m2 = tags["building"], shape.area
    if _stone(tags, shape):
        return "fort"
    if use in CHURCHES:
        return "church"
    if use in HOUSES:
        return "house"
    if use in SHEDS or area_m2 < SHED_M2:
        return "shed"
    return "house" if area_m2 < HOUSE_M2 else "block"


def _ramparts(within: BaseGeometry, along: LineString) -> Iterable[Polygon]:
    """The wall round `within`, or `along` a line that encloses nothing, in lengths."""
    lines = [_from_mid_edge(face.exterior) for face in _polygons(within)] or [along]
    for line in lines:
        for start, stop in pairwise(_cuts_m(line)):
            piece = substring(line, start, stop)
            yield from _polygons(
                piece.buffer(RAMPART_M / 2, cap_style="flat", join_style="mitre")
            )


def _cuts_m(line: LineString) -> np.ndarray:
    """Where along `line` its lengths meet: off its corners, which a cut would notch."""
    cuts = np.linspace(0.0, line.length, max(1, round(line.length / LENGTH_M)) + 1)
    corners = np.cumsum(np.r_[0.0, np.hypot(*np.diff(np.array(line.coords).T))])
    side = np.searchsorted(corners[1:-1], cuts[1:-1])
    low, high = corners[side], corners[side + 1]
    clear = np.minimum(RAMPART_M, (high - low) / 2)
    cuts[1:-1] = np.clip(cuts[1:-1], low + clear, high - clear)
    return cuts


def _from_mid_edge(ring: LinearRing) -> LineString:
    """`ring` cut open away from its corners, where a cut would leave a notch."""
    corners = np.array(ring.coords)[:-1]
    middle = (corners[0] + corners[-1]) / 2
    return LineString([middle, *corners, middle])


def _shape(plan: _Plan, item: Item, made: str) -> BaseGeometry:
    """What an element covers, a pier's line and a tower's point widened."""
    if item["type"] == "node" and made in TOWERS:
        at = plan.points([item])[0]
        return Point(at).buffer(TOWER_RADIUS_M, quad_segs=3)
    shape = plan.area(item)
    if made in DECKS_M and shape.is_empty and item["type"] == "way":
        return plan.line(item).buffer(DECKS_M[made] / 2, cap_style="flat")
    return shape


class _Candidate(NamedTuple):
    number: int
    part: Polygon
    kind: Kind
    whole: bool
    tags: dict[str, str]


class _Parts:
    """The `building:part` areas but roofs, and raised ones of unknown height, each
    given to at most one building.
    """

    def __init__(self, plan: _Plan, candidates: Sequence[_Candidate]) -> None:
        wholes = [c for c in candidates if not c.whole]
        self._slot = {id(c): i for i, c in enumerate(wholes)}
        self._by_whole: list[list[tuple[Polygon, dict[str, str]]]] = [
            [] for _ in wholes
        ]
        tree = STRtree([c.part for c in wholes])
        for item, tags in plan.items:
            if (
                tags.get("building:part", "no") in ("no", "roof")
                or (_raised(tags) and math.isnan(_height_m(tags)))
                or (area := plan.area(item)).is_empty
            ):
                continue
            least = max(area.area / 2, PLAN_M2)
            best_score: tuple[float, float, tuple[float, ...]] | None = None
            best_index: int | None = None
            for i in tree.query(area, "intersects"):
                whole = wholes[int(i)].part
                inter = area.intersection(whole).area
                if inter > least:
                    score = (
                        inter,
                        -whole.area,
                        tuple(round(v, 3) for v in whole.bounds),
                    )
                    if best_score is None or score > best_score:
                        best_score, best_index = score, int(i)
            if best_index is not None:
                self._by_whole[best_index].append((area, tags))

    def of(self, candidate: _Candidate) -> list[tuple[Polygon, dict[str, str]]]:
        """`candidate`'s outline cut into its parts and what they leave of it, each
        with its tags: a part's own over its building's. Where parts overlap the
        tallest shows, and the roof of one known to be lower goes on beneath it.
        Each is solid to the ground.
        """
        whole, tags = candidate.part, candidate.tags
        shared = {k: v for k, v in tags.items() if k not in FEET}
        unmeasured = {k: v for k, v in shared.items() if k not in HEIGHTS}
        within = [
            (area, (shared if math.isnan(_height_m(own)) else unmeasured) | own)
            for area, own in self._by_whole[self._slot[id(candidate)]]
        ]
        within = _held(within, whole, _height_m(tags))
        if not within:
            return [(whole, tags)]
        within.sort(key=lambda part: -np.nan_to_num(_height_m(part[1])))
        cut, before = [], []
        for area, said in [*within, (whole, tags)]:
            high_m, inside = _height_m(said), area.intersection(whole)
            lower = unary_union([a for a, m in before if not m >= high_m])
            kept = []
            for piece in _solid(inside.difference(unary_union([a for a, _ in before]))):
                filled = Polygon(piece.exterior).intersection(inside).difference(lower)
                kept += [(p, said) for p in _polygons(filled) if p.area >= PLAN_M2]
            cut += kept
            before.append((unary_union([p for p, _ in kept]), high_m))
        return cut


def _held(
    parts: Iterable[tuple[Polygon, dict[str, str]]], whole: Polygon, whole_m: float
) -> list[tuple[Polygon, dict[str, str]]]:
    """`parts` but those over more air than they are tall: a canopy or a deck, whose
    walls run down to the ground would be a tower. The air is over what reaches highest
    under most of one: parts that start lower and, where there are none, its building,
    `whole_m` high.
    """
    held: list[tuple[Polygon, dict[str, str]]] = []
    for area, tags in sorted(parts, key=lambda part: _foot_m(part[1])):
        if _raised(tags):
            foot_m, inside = _foot_m(tags), area.intersection(whole)
            under = [(a, _height_m(on)) for a, on in held if _foot_m(on) < foot_m]
            bare = inside.difference(unary_union([a for a, _ in under]))
            under.append((bare, whole_m))
            floor_m = 0.0
            for _, top_m in under:
                reach = unary_union([a for a, high_m in under if high_m >= top_m])
                if reach.intersection(inside).area > inside.area / 2:
                    floor_m = max(floor_m, top_m)
            tall_m, air_m = _height_m(tags) - foot_m, foot_m - floor_m
            if tall_m <= 0.0 or tall_m < air_m:
                continue
        held.append((area, tags))
    return held


def _solid(shape: BaseGeometry) -> list[Polygon]:
    """`shape` without the slivers two outlines that nearly agree leave."""
    return _polygons(shape.buffer(-SLIVER_M).buffer(SLIVER_M, join_style="mitre"))


def _rank(
    c: _Candidate,
) -> tuple[
    bool,
    bool,
    bool,
    float,
    int,
    float,
    tuple[tuple[str, str], ...],
    tuple[float, ...],
]:
    high_m = _height_m(c.tags)
    known = not math.isnan(high_m)
    explicit = "height" in c.tags and known
    rich = sum(bool(c.tags.get(tag)) for tag in TAGS.values())
    return (
        c.whole,
        explicit,
        known,
        high_m if known else 0.0,
        rich,
        c.part.area,
        tuple(sorted(c.tags.items())),
        tuple(round(v, 3) for v in c.part.bounds),
    )


def _same_outline(a: _Candidate, b: _Candidate) -> bool:
    if (a.kind == "pier") != (b.kind == "pier"):
        return False
    inter = a.part.intersection(b.part).area
    if inter < SAME_OUTLINE * (a.part.area + b.part.area - inter):
        return False
    return not _solid(a.part.symmetric_difference(b.part))


def _merge_cluster(members: list[_Candidate]) -> _Candidate:
    ordered = sorted(members, key=_rank, reverse=True)
    winner = ordered[0]
    merged = dict(winner.tags)
    for loser in ordered[1:]:
        for key, value in loser.tags.items():
            if key not in merged and key not in HEIGHTS and key not in FEET:
                merged[key] = value
    return winner._replace(tags=merged)


def _unique(candidates: list[_Candidate]) -> list[_Candidate]:
    parent = list(range(len(candidates)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tree = STRtree([c.part for c in candidates])
    for i, cand in enumerate(candidates):
        for j in tree.query(cand.part, "intersects"):
            other = int(j)
            if other > i and _same_outline(cand, candidates[other]):
                parent[find(other)] = find(i)

    clusters: dict[int, list[int]] = {}
    for i in range(len(candidates)):
        clusters.setdefault(find(i), []).append(i)

    kept = [
        (min(members), _merge_cluster([candidates[i] for i in members]))
        for members in clusters.values()
    ]
    kept.sort(key=lambda pair: pair[0])
    return [cand for _, cand in kept]


def _structures(
    plan: _Plan,
) -> Iterable[tuple[int, Polygon, Kind, float, dict[str, str]]]:
    """Each one's element number, plan, kind, walls' height or NaN, and tags."""
    candidates: list[_Candidate] = []
    for number, (item, tags) in enumerate(plan.items):
        made, use = tags.get("man_made", ""), tags.get("building", "no")
        shape = _shape(plan, item, made)
        parts, kind = _polygons(shape), None
        if made in DECKS_M:
            kind = "pier"
        elif made in TOWERS:
            kind = "tower"
        elif use == "no" and _fortified(tags):
            kind, parts = "fort", _ramparts(shape, plan.line(item))
        elif use in ("no", "roof"):
            continue
        for part in parts:
            if part.area < PLAN_M2 or not SQUARE.contains(part):
                continue
            its = kind or _kind(tags, part)
            candidates.append(
                _Candidate(number, part, its, bool(kind or its in WHOLE), tags)
            )
    kept = _unique(candidates)
    inside = _Parts(plan, kept)
    for cand in kept:
        pieces = [(cand.part, cand.tags)] if cand.whole else inside.of(cand)
        for piece, said in pieces:
            high_m = math.nan if cand.kind == "pier" else _height_m(said)
            yield cand.number, piece, cand.kind, high_m, said


def drawn(items: Iterable[Item], lat_deg: float, lon_deg: float) -> dict[str, Any]:
    """`map.npz`'s arrays. A structure's rings follow each other in `corner_m`, its
    outline first, anticlockwise, then its courtyards; `ring_of` numbers whose each is.
    Those of one building share its number in `building`.
    """
    plan = _Plan(items, lat_deg, lon_deg)
    rings, ring_of, kinds, heights_m, tagged = [], [], [], [], []
    buildings = []
    for number, part, kind, high_m, tags in _structures(plan):
        outline = orient(part.simplify(CORNER_M))
        for ring in (outline.exterior, *outline.interiors):
            rings.append(np.array(ring.coords)[:-1])
            ring_of.append(len(kinds))
        kinds.append(kind)
        buildings.append(number)
        heights_m.append(high_m)
        tagged.append([tags.get(tag, "") for tag in TAGS.values()])
    texts = np.array(tagged, np.str_).reshape(-1, len(TAGS))
    return {
        "lat_deg": lat_deg,
        "lon_deg": lon_deg,
        "half_m": HALF_M,
        "land": _land(plan),
        "corner_m": np.concatenate([np.zeros((0, 2)), *rings]).astype(np.float32),
        "corners": np.array([len(ring) for ring in rings], np.int32),
        "ring_of": np.array(ring_of, np.int32),
        "height_m": np.array(heights_m, np.float32),
        "kind": np.array(kinds, np.str_),
        "building": np.array(buildings, np.int32),
        **dict(zip(TAGS, texts.T, strict=True)),
    }


def tiles(
    url: str, tile_deg: int, bounds_deg: tuple[float, float, float, float]
) -> Iterable[str]:
    """`url` for each tile that meets the bounds, named for its south-west corner.

    Bounds across the 180th meridian have their west greater than their east.
    """
    if bounds_deg[0] > bounds_deg[2]:
        bounds_deg = (bounds_deg[0], bounds_deg[1], bounds_deg[2] + 360, bounds_deg[3])
    west, south, east, north = (math.floor(edge / tile_deg) for edge in bounds_deg)
    for lat in range(south * tile_deg, (north + 1) * tile_deg, tile_deg):
        for turned in range(west * tile_deg, (east + 1) * tile_deg, tile_deg):
            lon = (turned + 180) % 360 - 180
            yield url.format(
                lat=f"{'S' if lat < 0 else 'N'}{abs(lat):02d}",
                lon=f"{'W' if lon < 0 else 'E'}{abs(lon):03d}",
            )


def sampled(
    urls: Iterable[str],
    frame: str,
    half_m: float,
    cell_m: float,
    resampling: Resampling,
    missing: np.generic,
) -> np.ndarray:
    """(X, Y), the tiles over a square in `frame`, and `missing`, a scalar of their
    dtype, where there is none: neither satellite has tiles of open sea.
    """
    out = np.full(_cells(half_m, cell_m), missing)
    for url in urls:
        try:
            tile = rasterio.open(url)
        except RasterioIOError as error:
            if "404" not in str(error):
                raise
            continue
        with tile:
            reproject(
                rasterio.band(tile, 1),
                out,
                dst_transform=_rows(half_m, cell_m),
                dst_crs=frame,
                dst_nodata=missing.item(),
                init_dest_nodata=False,
                resampling=resampling,
            )
    return _raster_to_xy(out)


def bared(surface_m: np.ndarray, cover: np.ndarray) -> np.ndarray:
    """The ground under a radar's surface on `NEAR_CELL_M` cells, NaN kept."""
    # Judgement: the widest roof or yard an opening takes off, in cells, in a town and
    # elsewhere, where a wider one would flatten small hills.
    town, open_ground = 9, 3
    # Judgement: lower, a village's yards would flatten the hill it stands on.
    town_share = 0.35
    # Judgement: half of a wood's height, as the radar sees into it, and the blurs that
    # hide its edge's step and the openings' corners, in cells.
    wood_m, edge, corner = 7.0, 1.5, 1.0
    up_m = np.nan_to_num(surface_m).astype(np.float32)
    built = cv2.blur((cover == BUILT).astype(np.float32), (town, town)) > town_share
    in_town, outside = (
        cv2.morphologyEx(up_m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        for k in (town, open_ground)
    )
    trees = cv2.GaussianBlur((cover == TREES).astype(np.float32), (0, 0), edge)
    ground_m = np.where(built, in_town, outside) - wood_m * trees
    smooth_m = cv2.GaussianBlur(ground_m, (0, 0), corner)
    return np.where(np.isnan(surface_m), np.nan, smooth_m).astype(np.float32)


def terrain(lat_deg: float, lon_deg: float) -> dict[str, Any]:
    """`terrain.npz`'s arrays: metres over the sea and WorldCover's classes, (X, Y)."""
    frame = _frame(lat_deg, lon_deg)
    # Judgement: enough past the square that its edge has ground on both sides.
    near_half_m = HALF_M + 200.0
    out: dict[str, Any] = {}
    for name, half_m, cell_m, up, of in (
        ("near", near_half_m, NEAR_CELL_M, Resampling.bilinear, Resampling.nearest),
        ("far", FAR_HALF_M, FAR_CELL_M, Resampling.average, Resampling.mode),
    ):
        square = (frame, half_m, cell_m)
        bounds_deg = _bounds_deg(lat_deg, lon_deg, half_m)
        dem = tiles(DEM, DEM_TILE_DEG, bounds_deg)
        cover = tiles(COVER, COVER_TILE_DEG, bounds_deg)
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            ground_m = sampled(dem, *square, up, np.float32(np.nan))
            out[f"{name}_cover"] = sampled(cover, *square, of, np.uint8(NONE))
        if name == "near":
            if np.isnan(ground_m).all() or not out["near_cover"].any():
                raise ValueError(f"no satellite saw the ground at {lat_deg}, {lon_deg}")
            ground_m = bared(ground_m, out["near_cover"])
        # Judgement: finer than the radar measures, and a third of the file.
        out[f"{name}_ground_m"] = ground_m.round(1)
        out[f"{name}_half_m"] = half_m
    return out


def survey(
    folder: Path,
    lat_deg: float,
    lon_deg: float,
    style: Style,
    woods: WoodsName,
    shore: Shore,
) -> str:
    """Writes a coast's two files into `folder` and gives its entry for `coasts.toml`,
    named for the folder. Its tide is for a person to fill in.
    """
    parts = {
        "map": drawn(ask(lat_deg, lon_deg), lat_deg, lon_deg),
        "terrain": terrain(lat_deg, lon_deg),
    }
    folder.mkdir(parents=True, exist_ok=True)
    entry: dict[str, Any] = {
        "description": f"The coast at {lat_deg}, {lon_deg}.",
        "style": style,
        "woods": woods,
        "shore": shore,
        "high_water_m": 0.0,
    }
    for name, arrays in parts.items():
        path = folder.resolve() / f"{name}.npz"
        with atomic.replacing(path) as part, part.open("wb") as out:
            np.savez_compressed(out, **arrays)
        entry[name] = {"url": path.as_uri(), "sha256": digest(path)}
    return tomli_w.dumps({folder.resolve().name: entry})
