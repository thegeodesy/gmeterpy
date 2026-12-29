"""Exercise publication guards using independent wheel and source metadata."""

import io
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_dependencies import check_dependencies
from validate_release import validate


class ReleaseValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def distributions(
        self,
        wheel="1.2.3",
        sdist=None,
        project="example",
        wheel_requires=(),
        sdist_requires=(),
    ):
        if sdist is None:
            sdist = wheel

        def metadata(version, requirements):
            return (
                f"Metadata-Version: 2.4\nName: {project}\nVersion: {version}\n"
                + "".join(f"Requires-Dist: {r}\n" for r in requirements)
            ).encode()

        with zipfile.ZipFile(self.directory / "example.whl", "w") as archive:
            archive.writestr(
                "example.dist-info/METADATA", metadata(wheel, wheel_requires)
            )
        with tarfile.open(self.directory / "example.tar.gz", "w:gz") as archive:
            data = metadata(sdist, sdist_requires)
            info = tarfile.TarInfo("example/PKG-INFO")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))

    def test_installed_dependencies(self):
        names = ["gmeterpy", "thegeodesy", "astropy-iers-data"]
        check_dependencies(names)
        for transitive in ("Astropy", "PySHTOOLS"):
            with self.subTest(package=transitive):
                with self.assertRaisesRegex(ValueError, transitive.lower()):
                    check_dependencies([*names, transitive])

    def test_gravity_dependencies_include_data_files(self):
        data = "astropy-iers-data"
        self.distributions(
            project="gMeterPy", wheel_requires=(data,), sdist_requires=(data,)
        )
        self.assertEqual(validate("gmeterpy", self.directory), "1.2.3")

    def test_gravity_dependencies_in_either_distribution(self):
        for requirements in (
            {"wheel_requires": ("Astropy>=6",)},
            {"sdist_requires": ('pyshtools; extra == "dev"',)},
        ):
            with self.subTest(requirements=requirements):
                self.distributions(project="gMeterPy", **requirements)
                with self.assertRaisesRegex(ValueError, "dependencies"):
                    validate("gmeterpy", self.directory)

    def test_matching_release(self):
        self.distributions()
        self.assertEqual(validate("example", self.directory, "v1.2.3"), "1.2.3")

    def test_prerelease(self):
        self.distributions("1.3.0rc1")
        self.assertEqual(validate("example", self.directory, "v1.3.0rc1"), "1.3.0rc1")

    def test_wrong_tag(self):
        self.distributions()
        with self.assertRaisesRegex(ValueError, "tag"):
            validate("example", self.directory, "v1.2.4")

    def test_mismatched_artifacts(self):
        self.distributions(sdist="1.2.4")
        with self.assertRaisesRegex(ValueError, "differ"):
            validate("example", self.directory)

    def test_wrong_project(self):
        self.distributions(project="another-project")
        with self.assertRaisesRegex(ValueError, "name"):
            validate("example", self.directory)

    def test_fallback_version(self):
        for version in ("0.0.0", "0.0.0.dev0", "0+unknown"):
            with self.subTest(version=version):
                self.distributions(version)
                with self.assertRaisesRegex(ValueError, "Fallback"):
                    validate("example", self.directory)

    def test_development_tag(self):
        self.distributions("1.3.0.dev1")
        with self.assertRaisesRegex(ValueError, "development"):
            validate("example", self.directory, "v1.3.0.dev1")

    def test_ambiguous_artifacts(self):
        self.distributions()
        (self.directory / "second.whl").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            validate("example", self.directory)
