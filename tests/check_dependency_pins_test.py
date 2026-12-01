#!/usr/bin/env python3
"""Focused tests for dependency artifact provenance checks."""

from __future__ import annotations

import contextlib
import hashlib
import io
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check_dependency_pins", ROOT / "tools/check_dependency_pins.py"
)
assert SPEC is not None and SPEC.loader is not None
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)


class DependencyArtifactTest(unittest.TestCase):
    def test_match_mismatch_and_missing_artifact(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dprc-dependency-pin-") as temporary:
            root = Path(temporary)
            repository = root / "dependency"
            repository.mkdir()
            subprocess.run(["git", "init", "-q", str(repository)], check=True)
            subprocess.run(
                ["git", "-C", str(repository), "config", "user.name", "Test"],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(repository),
                    "config",
                    "user.email",
                    "test@example.invalid",
                ],
                check=True,
            )

            artifact = repository / "reviewed.dat"
            reviewed_bytes = b"reviewed dependency bytes\n"
            artifact.write_bytes(reviewed_bytes)
            subprocess.run(
                ["git", "-C", str(repository), "add", "reviewed.dat"], check=True
            )
            subprocess.run(
                ["git", "-C", str(repository), "commit", "-qm", "fixture"],
                check=True,
            )
            revision = subprocess.run(
                ["git", "-C", str(repository), "rev-parse", "HEAD"],
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            ).stdout.strip()
            dependency = {
                "name": "fixture",
                "path": "dependency",
                "revision": revision,
                "required": True,
                "artifacts": [
                    {
                        "path": "reviewed.dat",
                        "sha256": hashlib.sha256(reviewed_bytes).hexdigest(),
                    }
                ],
            }

            matched = CHECKER.inspect_dependency(root, dependency)
            self.assertTrue(matched["artifacts_match"])
            self.assertEqual(CHECKER.dependency_state(matched), "ok")

            artifact.write_bytes(b"changed bytes\n")
            mismatched = CHECKER.inspect_dependency(root, dependency)
            self.assertFalse(mismatched["artifacts_match"])
            self.assertEqual(
                CHECKER.dependency_state(mismatched), "artifact-mismatch"
            )

            artifact.unlink()
            missing = CHECKER.inspect_dependency(root, dependency)
            self.assertFalse(missing["artifacts"][0]["available"])
            self.assertEqual(CHECKER.dependency_state(missing), "artifact-mismatch")


    def test_explicit_xtbloom_revision_retains_other_checks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dprc-release-pin-") as temporary:
            root = Path(temporary)
            (root / "config").mkdir()
            artifact_bytes = b"reviewed parameter bytes\n"
            entries = []
            for name in ("lammps", "xtbloom"):
                repository = root / name
                repository.mkdir()
                subprocess.run(["git", "init", "-q", str(repository)], check=True)
                (repository / "parameters.dat").write_bytes(artifact_bytes)
                subprocess.run(
                    ["git", "-C", str(repository), "add", "parameters.dat"],
                    check=True,
                )
                subprocess.run(
                    [
                        "git", "-C", str(repository),
                        "-c", "user.name=Test",
                        "-c", "user.email=test@example.invalid",
                        "commit", "-qm", "fixture",
                    ],
                    check=True,
                )
                status, revision = CHECKER.git_output(repository, "rev-parse", "HEAD")
                self.assertEqual(status, 0)
                entries.append({
                    "name": name,
                    "path": name,
                    "revision": revision,
                    "required": True,
                    "artifacts": [{
                        "path": "parameters.dat",
                        "sha256": hashlib.sha256(artifact_bytes).hexdigest(),
                    }],
                })
            actual_xtbloom = entries[1]["revision"]
            entries[1]["revision"] = "0" * 40
            manifest = root / "config/dependencies.json"

            def write_manifest() -> None:
                manifest.write_text(
                    json.dumps({"schema_version": 2, "dependencies": entries}),
                    encoding="utf-8",
                )

            def run_checker(*args: str) -> int:
                with (
                    mock.patch.object(CHECKER, "__file__", str(root / "tools/check.py")),
                    mock.patch("sys.argv", ["check.py", "--required-only", *args]),
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    return CHECKER.main()

            write_manifest()
            self.assertEqual(run_checker(), 1)
            self.assertEqual(run_checker("--xtbloom-revision", actual_xtbloom), 0)
            with self.assertRaises(SystemExit) as invalid:
                run_checker("--xtbloom-revision", "main")
            self.assertEqual(invalid.exception.code, 2)

            # The explicit revision must not bypass parameter hashes or cleanliness.
            artifact = root / "xtbloom/parameters.dat"
            artifact.write_bytes(b"changed parameter bytes\n")
            self.assertEqual(run_checker("--xtbloom-revision", actual_xtbloom), 1)
            self.assertEqual(
                run_checker("--xtbloom-revision", actual_xtbloom, "--allow-dirty"), 1
            )
            artifact.write_bytes(artifact_bytes)
            self.assertEqual(run_checker("--xtbloom-revision", actual_xtbloom), 0)

            # LAMMPS remains pinned independently.
            entries[0]["revision"] = "0" * 40
            write_manifest()
            self.assertEqual(run_checker("--xtbloom-revision", actual_xtbloom), 1)


if __name__ == "__main__":
    unittest.main()
