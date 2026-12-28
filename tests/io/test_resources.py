"""Exercise Pooch's cache and integrity checks without using the network."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import platformdirs
import pooch
import pytest

from gmeterpy.cli import data as command
from gmeterpy.cli import otl
from gmeterpy.io import read_blq, resources
from gmeterpy.models.ocean_loading import _eot20

ATLAS = (
    Path(__file__).parents[1] / "models" / "ocean_loading" / "data" / "ocean_tides.zip"
)


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Any unexpected network access is an error, including on a cache hit."""

    def reject(*args, **kwargs):
        pytest.fail("Unexpected HTTP request")

    monkeypatch.setattr(pooch.HTTPDownloader, "__call__", reject)
    monkeypatch.setenv("GMETERPY_DATA", str(tmp_path / "cache"))


@pytest.fixture
def downloads(monkeypatch):
    """Keep Pooch's staging and hashing real, replacing only the HTTP transfer."""
    files = {"eot20": ATLAS.read_bytes(), "gshhg": b"synthetic shoreline"}
    registry = dict(resources.DATASETS)
    contents = {}
    for name, raw in files.items():
        entry = registry[name]
        contents[entry.url] = raw
        registry[name] = replace(
            entry, size_bytes=len(raw), sha256=sha256(raw).hexdigest()
        )

    requests = []

    def download(self, url, output_file, pooch):
        requests.append(url)
        Path(output_file).write_bytes(contents[url])

    monkeypatch.setattr(resources, "DATASETS", registry)
    monkeypatch.setattr(pooch.HTTPDownloader, "__call__", download)
    return requests


def test_catalogue_is_offline_and_identifies_each_release(tmp_path, capsys):
    command.main(["list"])
    output = capsys.readouterr().out

    assert set(resources.DATASETS) == {
        "eot20",
        "dtu23",
        "got5.5",
        "re14",
        "gshhg",
        "scar-7.12",
        "scar-7.13",
    }
    assert len({d.filename for d in resources.DATASETS.values()}) == len(
        resources.DATASETS
    )
    for name, entry in resources.DATASETS.items():
        assert name in output and entry.title in output and entry.citation in output
        assert f"{entry.size_bytes / 1e6:.1f} MB" in output
        assert entry.url.startswith("https://")
        assert len(bytes.fromhex(entry.sha256)) == 32
        assert Path(entry.filename).name == entry.filename
    assert not (tmp_path / "cache").exists()


def test_fetch_reuses_the_verified_cache_and_honours_explicit_directory(
    downloads, tmp_path, monkeypatch
):
    item = resources.DATASETS["eot20"]
    monkeypatch.chdir(tmp_path)

    first = resources.fetch("EOT20")
    again = resources.fetch("eot20")
    other = resources.fetch("eot20", cache_dir="field data")

    assert (
        first == again == resources.check("eot20") == tmp_path / "cache" / item.filename
    )
    assert other == resources.check("eot20", cache_dir="field data")
    assert other == tmp_path / "field data" / item.filename
    assert first.read_bytes() == other.read_bytes() == ATLAS.read_bytes()
    assert downloads == [item.url, item.url]


def test_default_platform_cache(monkeypatch, tmp_path, downloads):
    monkeypatch.delenv("GMETERPY_DATA")
    monkeypatch.setattr(platformdirs, "user_cache_dir", lambda name: tmp_path / name)

    path = resources.fetch("gshhg")

    assert path == tmp_path / "gmeterpy" / resources.DATASETS["gshhg"].filename
    assert resources.check("gshhg") == path
    assert len(downloads) == 1


def test_external_archive_is_verified_in_place(downloads, tmp_path, capsys):
    archive = tmp_path / "already downloaded.zip"
    archive.write_bytes(ATLAS.read_bytes())

    assert resources.check("eot20", archive) == archive
    command.main(["check", "EOT20", "--file", str(archive)])

    assert capsys.readouterr().out.strip() == str(archive)
    assert downloads == []
    assert not (tmp_path / "cache").exists()
    with pytest.raises(ValueError, match="either"):
        resources.check("eot20", archive, cache_dir=tmp_path)


def test_missing_files_and_unknown_names_do_not_trigger_downloads(tmp_path):
    with pytest.raises(FileNotFoundError):
        resources.check("eot20")
    with pytest.raises(ValueError, match="Unknown dataset"):
        resources.fetch("../eot20")
    with pytest.raises(ValueError, match="Unknown dataset"):
        resources.check("other")

    assert not (tmp_path / "cache").exists()


def test_modified_cache_is_never_silently_replaced(downloads):
    path = resources.fetch("gshhg")
    path.write_bytes(b"unexpected data")

    with pytest.raises(ValueError, match="SHA-256"):
        resources.check("gshhg")
    with pytest.raises(ValueError, match="SHA-256"):
        resources.fetch("gshhg")

    assert path.read_bytes() == b"unexpected data"
    assert len(downloads) == 1


def test_cache_link_can_be_reused_but_never_replaced(tmp_path, downloads):
    link = tmp_path / resources.DATASETS["eot20"].filename
    archive = tmp_path / "external.zip"
    try:
        link.symlink_to(archive)
    except OSError as exc:
        pytest.skip(f"Cannot create symbolic links here: {exc}")

    with pytest.raises(FileNotFoundError):
        resources.fetch("eot20", cache_dir=tmp_path)
    assert link.is_symlink()

    archive.write_bytes(ATLAS.read_bytes())
    assert resources.fetch("eot20", cache_dir=tmp_path) == link
    assert link.is_symlink()
    assert downloads == []


def test_directory_cannot_stand_in_for_a_zip(tmp_path):
    location = tmp_path / resources.DATASETS["gshhg"].filename
    location.mkdir()

    with pytest.raises(ValueError, match="regular archive file"):
        resources.fetch("gshhg", cache_dir=tmp_path)


def test_unresolved_home_directory_stops_before_download(monkeypatch, capsys):
    def unavailable(path):
        raise RuntimeError("Could not determine home directory")

    monkeypatch.setattr(Path, "expanduser", unavailable)
    with pytest.raises(SystemExit) as exc:
        command.main(["fetch", "gshhg", "--cache-dir", "~unknown/data"])

    assert exc.value.code == 2
    assert "Cannot expand the home directory" in capsys.readouterr().err


@pytest.mark.parametrize("interrupted", [True, False])
def test_failed_transfer_leaves_no_cached_file(
    monkeypatch, tmp_path, capsys, interrupted
):
    def incomplete(self, url, output_file, pooch):
        Path(output_file).write_bytes(b"truncated archive")
        if interrupted:
            raise OSError("connection closed")

    monkeypatch.setattr(pooch.HTTPDownloader, "__call__", incomplete)
    with pytest.raises(SystemExit) as exc:
        command.main(["fetch", "scar-7.13"])

    result = capsys.readouterr()
    assert exc.value.code == 2
    assert not result.out
    assert "scar-7.13" in result.err
    message = "connection closed" if interrupted else "SHA256"
    assert message in result.err
    assert not list((tmp_path / "cache").iterdir())


@pytest.mark.parametrize(
    "args",
    [
        ["fetch", "gshhg", "unknown"],
        ["check", "scar-7.12"],
        ["check", "eot20", "gshhg", "--file", "a.zip"],
        ["check", "eot20", "--file", "a.zip", "--cache-dir", "."],
    ],
)
def test_invalid_requests_leave_no_paths_or_cache(args, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        command.main(args)

    assert exc.value.code == 2
    assert not capsys.readouterr().out
    assert not (tmp_path / "cache").exists()


def test_cli_paths_feed_the_existing_offline_model(
    downloads, capsys, tmp_path, monkeypatch
):
    cache = tmp_path / "archive cache"
    args = ["GSHHG", "eot20", "--cache-dir", str(cache)]
    command.main(["fetch", *args])
    paths = capsys.readouterr().out.splitlines()

    command.main(["check", *args])
    assert capsys.readouterr().out.splitlines() == paths
    assert paths == [
        str(cache / resources.DATASETS[k].filename) for k in ("gshhg", "eot20")
    ]

    # The example atlas has a coarse grid and a single wet equatorial node.
    monkeypatch.setattr(_eot20, "_LAT", np.linspace(-90, 90, 5))
    monkeypatch.setattr(_eot20, "_LON", np.linspace(0, 360, 9))
    output = tmp_path / "station.blq"
    otl.main(
        [
            "--model=eot20",
            paths[1],
            str(output),
            "--station=Test",
            "--lat=0",
            "--lon=180",
            "--height=25",
        ]
    )
    site = read_blq(output).gravity_harmonics("Test")

    assert len(site.coefficients_uGal) == 10
    assert downloads == [resources.DATASETS[k].url for k in ("gshhg", "eot20")]


def test_offline_verification_without_fetch_extra(downloads, monkeypatch, capsys):
    import sys

    cached = resources.fetch("gshhg")
    monkeypatch.setitem(sys.modules, "pooch", None)
    assert resources.check("gshhg") == cached
    assert resources.fetch("gshhg") == cached
    with pytest.raises(ImportError, match=r"gmeterpy\[fetch\]"):
        resources.fetch("eot20")
    with pytest.raises(SystemExit) as error:
        command.main(["fetch", "eot20"])
    assert error.value.code == 2
    assert "gmeterpy[fetch]" in capsys.readouterr().err
    assert len(downloads) == 1


def test_shared_verifier_and_downloader(downloads):
    from unittest.mock import patch

    from thegeodesy.data import DatasetFile

    with (
        patch.object(
            DatasetFile, "fetch", autospec=True, side_effect=DatasetFile.fetch
        ) as fetch,
        patch.object(
            DatasetFile, "verify", autospec=True, side_effect=DatasetFile.verify
        ) as verify,
    ):
        archive = resources.fetch("EOT20")
        assert resources.fetch("eot20") == archive
        assert resources.check("EOT20", archive) == archive
    assert fetch.call_count == 1 and verify.call_count == 2
    assert fetch.call_args.args[0].sha256 == resources.DATASETS["eot20"].sha256
    assert isinstance(fetch.call_args.kwargs["downloader"], pooch.HTTPDownloader)


def test_existing_local_filename_outside_portable_manifest(tmp_path, downloads):
    import os

    if os.name == "nt":
        pytest.skip("Colon is reserved on Windows")
    path = tmp_path / "survey:2025.zip"
    path.write_bytes(ATLAS.read_bytes())
    assert resources.check("eot20", path) == path
    path.write_bytes(bytes(path.stat().st_size))
    with pytest.raises(ValueError, match="SHA-256"):
        resources.check("eot20", path)
    assert not downloads


def test_unsupported_cache_rejected_before_download(downloads, monkeypatch):
    def unsupported(*args):
        raise OSError("unsupported")

    monkeypatch.setattr(resources.os, "link", unsupported)
    with pytest.raises(OSError, match="hard links"):
        resources.fetch("eot20")
    assert not downloads
