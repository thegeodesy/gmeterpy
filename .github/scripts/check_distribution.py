"""Test a built distribution in an isolated environment outside the checkout."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def install(directory, environment, *requirements):
    """Resolve one distribution and extra in a fresh environment."""
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(directory)], check=True
    )
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run(
        ["uv", "pip", "install", "--python", str(python), "--upgrade", *requirements],
        check=True,
        env=environment,
    )
    return python


def check_environment(python, environment):
    """Check installed packages, including transitive requirements."""
    script = Path(__file__).with_name("check_dependencies.py")
    subprocess.run([str(python), "-I", str(script)], check=True, env=environment)
    subprocess.run(
        ["uv", "pip", "check", "--python", str(python)], check=True, env=environment
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", choices=["gmeterpy", "pygeoid"])
    parser.add_argument("distribution", choices=["wheel", "sdist"])
    args = parser.parse_args()
    repository = Path(__file__).resolve().parents[2]
    pattern = "*.whl" if args.distribution == "wheel" else "*.tar.gz"
    artifacts = list((repository / "dist").glob(pattern))
    if len(artifacts) != 1:
        raise ValueError("Expected exactly one selected distribution in dist/")
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment["PYTHONNOUSERSITE"] = "1"
    with tempfile.TemporaryDirectory(prefix=f"{args.project}-installed-") as directory:
        work = Path(directory)
        artifact = str(artifacts[0])
        if args.project == "gmeterpy":
            # Resolve each extra independently so its constraints cannot
            # hide a dependency introduced by another installation.
            for name in ("base", "fetch", "docs", "dev"):
                requirement = artifact if name == "base" else f"{artifact}[{name}]"
                python = install(work / name, environment, requirement)
                check_environment(python, environment)
                if name in ("base", "fetch"):
                    subprocess.run(
                        [
                            str(python),
                            "-I",
                            "-c",
                            "import sys; from gmeterpy.io import resources; "
                            "assert resources.DATASETS and 'pooch' not in sys.modules; "
                            + (
                                "from importlib.util import find_spec; assert find_spec('pooch') is not None"
                                if name == "fetch"
                                else "from importlib.util import find_spec; assert find_spec('pooch') is None"
                            ),
                        ],
                        check=True,
                        env=environment,
                    )
            python = install(work / "venv", environment, f"{artifact}[test]")
            check_environment(python, environment)
        else:
            python = install(work / "venv", environment, artifact, "pytest")

        shutil.copytree(
            repository / "tests",
            work / "tests",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        if args.project == "gmeterpy":
            # Exercise the same vertical survey against each installed distribution.
            survey = Path("examples/vgfit/sochi.csv")
            (work / survey.parent).mkdir(parents=True)
            shutil.copyfile(repository / survey, work / survey)
        probe = (
            "from pathlib import Path; import sysconfig; "
            f"import {args.project} as package; "
            "assert Path(package.__file__).resolve().is_relative_to("
            "Path(sysconfig.get_path('purelib')).resolve()); "
            "assert package.__version__ not in ('0.0.0', '0+unknown'); "
            "print(package.__version__, package.__file__)"
        )
        subprocess.run(
            [str(python), "-c", probe], cwd=work, env=environment, check=True
        )
        subprocess.run(
            [
                str(python),
                "-m",
                "pytest",
                "tests",
                "-q",
                "-o",
                "addopts=",
                "--import-mode=importlib",
            ],
            cwd=work,
            env=environment,
            check=True,
        )
        if args.project == "gmeterpy":
            # Run a real installed entry point from outside the source tree.
            subprocess.run(
                [str(python.parent / "vgfit"), "-i", str(survey), "-n", "Sochi"],
                cwd=work,
                env={**environment, "MPLBACKEND": "Agg"},
                check=True,
            )
            report = (work / "vg_Sochi_fit_all.txt").read_text()
            # Frozen prediction rounded to the precision printed by vgfit.
            if "0.000 --> 0.700 m, -240.6 +/- 2.2 uGal" not in " ".join(report.split()):
                raise ValueError("Unexpected Sochi gravity transfer")
            if not (work / "Sochi_all.png").read_bytes().startswith(b"\x89PNG"):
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
                    cwd=work,
                    env=environment,
                    check=True,
                )


if __name__ == "__main__":
    main()
