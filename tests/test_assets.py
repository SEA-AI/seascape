"""Manifest parsing, and the digest gate in front of the cache."""

import hashlib
import re
import tomllib
import urllib.error
import urllib.request
from collections.abc import Iterator
from email.message import Message
from io import BytesIO
from pathlib import Path, PurePosixPath

import pytest
from pydantic import ValidationError

from seascape import assets
from seascape.config import PRESETS

BODY = b"not really a mesh"
DIGEST = hashlib.sha256(BODY).hexdigest()


@pytest.fixture
def one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A one-entry manifest served over `file://`, cached under `tmp_path`."""
    source = tmp_path / "source.fbx"
    source.write_bytes(BODY)
    manifest = tmp_path / "assets.toml"
    manifest.write_text(
        f'[ship]\nkind = "hull"\nmaterial = "steel"\ndescription = "A hull."\n'
        'category = "ship"\n'
        "category_id = 1\n"
        f'url = "{source.as_uri()}"\n'
        f'sha256 = "{DIGEST}"\nlength_m = 1.0\ndraught_m = 0.1\ntriangles = 1\n'
        'texture_px = []\nlicence = "CC0-1.0"\nattribution = "nobody"\n'
    )
    monkeypatch.setattr(assets, "MANIFEST", manifest)
    monkeypatch.setattr(assets, "CACHE", tmp_path / "cache")
    assets.manifest.cache_clear()
    yield source
    assets.manifest.cache_clear()


def test_every_object_preset_names_an_asset() -> None:
    """A preset is validated only when a scenario uses it."""
    for preset in sorted((PRESETS / "objects").glob("*.toml")):
        with preset.open("rb") as handle:
            assert tomllib.load(handle)["asset"] in assets.manifest(), preset


def test_a_category_has_one_id_and_an_id_one_category() -> None:
    pairs = {(mesh.category, mesh.category_id) for mesh in assets.manifest().values()}
    assert len({name for name, _ in pairs}) == len({i for _, i in pairs}) == len(pairs)
    assert min(i for _, i in pairs) == 1


def test_every_url_ends_in_a_bare_extension() -> None:
    """The cached filename takes its suffix off the URL, so the URL must end in one."""
    for name, asset in assets.manifest().items():
        assert re.fullmatch(r"\.[a-z0-9]+", PurePosixPath(asset.url).suffix), name


def test_fetch_downloads_once(one: Path) -> None:
    first = assets.fetch("ship")
    assert first.read_bytes() == BODY
    assert first.suffix == ".fbx"

    one.unlink()
    assert assets.fetch("ship") == first


@pytest.mark.usefixtures("one")
def test_fetch_replaces_a_cache_that_misses_the_digest() -> None:
    assets.fetch("ship").write_bytes(b"an older mesh")
    assert assets.fetch("ship").read_bytes() == BODY


def test_fetch_keeps_a_stale_cache_when_the_download_fails(one: Path) -> None:
    cached = assets.fetch("ship")
    cached.write_bytes(b"an older mesh")
    one.write_bytes(b"a different mesh")
    with pytest.raises(ValueError, match="manifest says"):
        assets.fetch("ship")
    assert cached.read_bytes() == b"an older mesh"


def test_fetch_puts_a_mesh_s_files_where_it_names_them(one: Path) -> None:
    with (one.parent / "assets.toml").open("a") as manifest:
        manifest.write(
            f'[ship.files."textures/skin.jpg"]\nurl = "{one.as_uri()}"\n'
            f'sha256 = "{DIGEST}"\n'
        )
    mesh = assets.fetch("ship")
    assert mesh == assets.CACHE / "ship" / "source.fbx"
    assert (mesh.parent / "textures" / "skin.jpg").read_bytes() == BODY


def test_a_file_outside_the_mesh_s_folder_is_refused() -> None:
    entry = dict(assets.manifest()["yacht"])
    entry["files"] = {"../../.bashrc": {"url": "x", "sha256": DIGEST}}
    with pytest.raises(ValueError, match="outside the mesh's folder"):
        assets.Hull.model_validate(entry)


@pytest.mark.parametrize(
    ("hub_mps", "rpm"),
    [(2.9, 0.0), (3.0, 5.0), (9.0, 6.45), (11.0, 7.56), (25.0, 7.56), (25.1, 0.0)],
)
def test_a_rotor_tracks_its_tip_speed_ratio_between_its_limits(hub_mps, rpm) -> None:
    """Parked, at its minimum, holding the ratio, at rated, parked past cut-out."""
    turbine = assets.manifest()["turbine_15mw_monopile"]
    assert isinstance(turbine, assets.Turbine)
    assert turbine.rotor.rpm(hub_mps) == pytest.approx(rpm, abs=0.01)


def test_a_rotor_s_limits_are_in_order() -> None:
    turbine = assets.manifest()["turbine_15mw_monopile"]
    assert isinstance(turbine, assets.Turbine)
    with pytest.raises(ValidationError, match="cut_in >= cut_out"):
        assets.Rotor.model_validate(turbine.rotor.model_dump() | {"cut_in_mps": 30.0})


def test_colours_cover_only_a_hull_s_paint() -> None:
    ship = assets.manifest()["patrol_vessel"]
    assert ship.zones is not None
    zones = ship.zones.model_dump(mode="json")
    bare = zones | {"materials": dict.fromkeys(zones["materials"], "bare_metal")}
    sold = {"red": "#FF0000"}

    assets.Hull.model_validate(ship.model_dump(mode="json") | {"colours": sold})
    with pytest.raises(ValidationError, match="zoned paint_hull"):
        assets.Hull.model_validate(
            ship.model_dump(mode="json") | {"zones": bare, "colours": sold}
        )


def test_an_asset_s_draught_lies_in_its_own_range() -> None:
    carrier = assets.manifest()["bulk_carrier"].model_dump(exclude={"zones"})
    with pytest.raises(ValidationError, match="outside draught_range_m"):
        assets.Hull.model_validate(carrier | {"draught_range_m": (5.0, 10.0)})


PRIVATE = "https://huggingface.co/datasets/a/b/resolve/c/map.npz"


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Hugging Face whose files only the token `good` reads, and no login."""

    def urlopen(asked: str | urllib.request.Request, **_: float) -> BytesIO:
        if isinstance(asked, str):
            code = 404 if "missing" in asked else 401
            raise urllib.error.HTTPError(asked, code, "refused", Message(), None)
        sent = asked.unredirected_hdrs["Authorization"]
        if sent == "Bearer good":
            return BytesIO(BODY)
        code = 503 if sent == "Bearer busy" else 401
        raise urllib.error.HTTPError(asked.full_url, code, "refused", Message(), None)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr(assets, "CACHE", tmp_path / "cache")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)


@pytest.mark.usefixtures("hub")
def test_a_private_file_is_read_with_the_login_kept(tmp_path: Path) -> None:
    (tmp_path / "huggingface").mkdir()
    (tmp_path / "huggingface" / "token").write_text("good\n")
    assert assets.download("map", PRIVATE, DIGEST).read_bytes() == BODY


@pytest.mark.usefixtures("hub")
@pytest.mark.parametrize("token", ["", "expired"])
def test_a_private_file_says_how_to_log_in(
    token: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", token)
    with pytest.raises(PermissionError, match="hf auth login") as refused:
        assets.download("map", PRIVATE, DIGEST)
    assert "expired" not in str(refused.value)


@pytest.mark.usefixtures("hub")
def test_a_token_s_newline_is_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "good\n")
    assert assets.download("map", PRIVATE, DIGEST).read_bytes() == BODY


@pytest.mark.usefixtures("hub")
@pytest.mark.parametrize(
    ("url", "token", "code"),
    [
        pytest.param("https://example.com/map.npz", "good", 401, id="another host"),
        pytest.param(PRIVATE.replace("map", "missing"), "good", 404, id="missing"),
        pytest.param(PRIVATE, "busy", 503, id="busy"),
    ],
)
def test_only_a_private_file_on_the_hub_asks_for_a_login(
    url: str, token: str, code: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", token)
    with pytest.raises(urllib.error.HTTPError) as refused:
        assets.download("map", url, DIGEST)
    assert refused.value.code == code
