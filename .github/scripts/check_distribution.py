"""Test one built distribution outside the checkout in clean environments."""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]


def install(directory, *requirements):
    """Resolve requirements independently for this interpreter and check the result."""
    subprocess.run(
        ["uv", "venv", "--python", sys.executable, str(directory)], check=True
    )
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), "--upgrade", *requirements],
        check=True,
    )
    subprocess.run(["uv", "pip", "check", "--python", str(python)], check=True)
    subprocess.run(
        [str(python), "-I", str(SCRIPTS / "check_dependencies.py")], check=True
    )
    return python


def test_environments(work, artifact):
    """Exercise the current and minimum supported foundation when they differ."""
    python = install(work / "current", f"{artifact}[test]")
    current = subprocess.check_output(
        [
            str(python),
            "-I",
            "-c",
            "from importlib.metadata import version; print(version('thegeodesy'))",
        ],
        text=True,
    ).strip()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    bounds = [
        match[1]
        for item in project["project"]["dependencies"]
        if (match := re.fullmatch(r"thegeodesy\s*>=\s*(\d+(?:\.\d+)*)", item, re.I))
    ]
    if len(bounds) != 1:
        raise ValueError("Expected one thegeodesy>=VERSION runtime requirement")
    minimum = bounds[0]
    print(f"thegeodesy minimum {minimum}, resolved {current}", flush=True)
    yield python
    if current != minimum:
        yield install(work / "minimum", f"{artifact}[test]", f"thegeodesy=={minimum}")


def run_tests(python, work, *paths):
    """Run installed tests without the checkout, user site or coverage defaults."""
    subprocess.run(
        [
            str(python),
            "-I",
            "-m",
            "pytest",
            "-q",
            "-o",
            "addopts=",
            "--import-mode=importlib",
            *paths,
        ],
        cwd=work,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("distribution", choices=["wheel", "sdist"])
    args = parser.parse_args()
    pattern = "*.whl" if args.distribution == "wheel" else "*.tar.gz"
    artifacts = list((ROOT / "dist").glob(pattern))
    if len(artifacts) != 1:
        raise ValueError("Expected exactly one selected distribution in dist/")
    artifact = artifacts[0]
    os.environ.pop("PYTHONPATH", None)
    os.environ["PYTHONNOUSERSITE"] = "1"
    with tempfile.TemporaryDirectory(prefix="installed-") as directory:
        work = Path(directory)
        for profile in ("base", "fetch", "docs", "dev"):
            requirement = (
                str(artifact) if profile == "base" else f"{artifact}[{profile}]"
            )
            python = install(work / profile, requirement)
            if profile in ("base", "fetch"):
                subprocess.run(
                    [str(python), "-I", str(SCRIPTS / "check_install.py"), profile],
                    cwd=work,
                    check=True,
                )

        for python in test_environments(work, artifact):
            case = python.parent.parent / "survey"
            shutil.copytree(
                ROOT / "tests",
                case / "tests",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )

            survey = Path("examples/vgfit/sochi.csv")
            (case / survey.parent).mkdir(parents=True)
            shutil.copyfile(ROOT / survey, case / survey)
            aboa = survey.with_name("makinen2010_table1.csv")
            shutil.copyfile(ROOT / aboa, case / aboa)
            subprocess.run(
                [str(python), "-I", str(SCRIPTS / "check_install.py"), "fetch"],
                cwd=case,
                check=True,
            )
            run_tests(python, case, "tests")

            # Run a real installed entry point from outside the source tree.
            subprocess.run(
                [str(python.parent / "vgfit"), "-i", str(survey), "-n", "Sochi"],
                cwd=case,
                env={**os.environ, "MPLBACKEND": "Agg"},
                check=True,
            )
            report = (case / "vg_Sochi_fit_all.txt").read_text()
            # Frozen prediction rounded to the precision printed by vgfit.
            if "0.000 --> 0.700 m, -240.6 +/- 2.2 uGal" not in " ".join(report.split()):
                raise ValueError("Unexpected Sochi gravity transfer")
            if not (case / "Sochi_all.png").read_bytes().startswith(b"\x89PNG"):
                raise ValueError("Missing Sochi profile plot")
            for command in [
                "gabl",
                "gmeterpy-data",
                "gphone",
                "loop",
                "otl",
                "scx2",
                "vgfit",
            ]:
                subprocess.run(
                    [str(python.parent / command), "--help"],
                    cwd=case,
                    check=True,
                )


if __name__ == "__main__":
    main()
