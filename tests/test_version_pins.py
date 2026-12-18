import re
import tomllib
from pathlib import Path

import yaml
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())


def test_dependencies_are_pinned_to_exact_versions() -> None:
    project = PROJECT["project"]
    groups = [
        project["dependencies"],
        *project["optional-dependencies"].values(),
        *PROJECT["dependency-groups"].values(),
        PROJECT["build-system"]["requires"],
    ]
    for group in groups:
        for dependency in group:
            specs = list(Requirement(dependency).specifier)
            assert len(specs) == 1, dependency
            assert specs[0].operator == "==" and "*" not in specs[0].version, dependency


def test_python_and_uv_are_pinned() -> None:
    python = (ROOT / ".python-version").read_text().strip()
    assert re.fullmatch(r"3\.11\.\d+", python)
    assert PROJECT["project"]["requires-python"] == f"=={python}"
    assert re.fullmatch(r"==\d+\.\d+\.\d+", PROJECT["tool"]["uv"]["required-version"])


def test_ci_uses_pinned_runner_actions_and_uv() -> None:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    assert "latest" not in workflow
    jobs = yaml.safe_load(workflow)["jobs"]
    for job in jobs.values():
        for entry in [job, *job.get("steps", [])]:
            if "uses" in entry:
                action = entry["uses"]
                assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", action), action
                if action.startswith("astral-sh/setup-uv@"):
                    assert (
                        f"=={entry['with']['version']}" == PROJECT["tool"]["uv"]["required-version"]
                    )
