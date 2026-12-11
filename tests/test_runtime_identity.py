from copy import deepcopy
from types import SimpleNamespace

import pytest

from src.protocol.runtime_identity import (
    SCHEMA,
    package_versions,
    runtime_compatible,
)


def distribution(name, version, requires=()):
    return SimpleNamespace(
        metadata={"Name": name},
        version=version,
        requires=list(requires),
    )


def test_transitive_dependencies():
    distributions = [
        distribution("Torch", "2.0", ["numpy", "filelock"]),
        distribution("NumPy", "2.0"),
        distribution("filelock", "3.0"),
        distribution("JupyterLab", "4.0"),
    ]

    critical, inventory = package_versions(
        distributions, roots=("torch",)
    )

    assert critical == [
        "filelock==3.0",
        "numpy==2.0",
        "torch==2.0",
    ]
    assert "jupyterlab==4.0" in inventory


def test_missing_dependency_rejected():
    with pytest.raises(ValueError, match="mancante"):
        package_versions(
            [distribution("torch", "2.0", ["numpy"])],
            roots=("torch",),
        )


def test_ambiguous_dependency_rejected():
    with pytest.raises(ValueError, match="ambigua"):
        package_versions(
            [
                distribution("torch", "2.0"),
                distribution("Torch", "3.0"),
            ],
            roots=("torch",),
        )


def test_optional_dependency_not_required():
    critical, _ = package_versions(
        [distribution(
            "torch", "2.0",
            ["optional-package; extra == 'optional'"]
        )],
        roots=("torch",),
    )
    assert critical == ["torch==2.0"]


def fixture():
    return dict(
        schema=SCHEMA,
        python="3.13.7",
        executable="/usr/bin/python",
        system="Linux",
        machine="x86_64",
        torch="2.15.0",
        numpy="2.5.5",
        accelerator={
            "backend": "cuda",
            "gpu": "NVIDIA L4",
            "capability": [8, 9],
        },
        packages=["numpy==2.5.5", "torch==2.15.0"],
        packages_all=[
            "numpy==2.5.5", "torch==2.15.0",
            "jupyterlab==4.0",
        ],
    )


def test_unrelated_package_change_allowed():
    original = fixture()
    current = deepcopy(original)
    current["packages_all"][-1] = "jupyterlab==5.0"

    assert runtime_compatible(original, current)


@pytest.mark.parametrize("key,value", [
    ("python", "3.14.0"),
    ("executable", "/different/python"),
    ("torch", "2.16.0"),
    ("numpy", "2.6.0"),
    ("machine", "arm64"),
    ("packages", ["numpy==2.5.6", "torch==2.15.0"]),
    ("accelerator", {"backend": "cuda", "gpu": "Tesla T4"}),
])
def test_scientific_change_rejected(key, value):
    original = fixture()
    current = deepcopy(original)
    current[key] = value

    assert not runtime_compatible(original, current)


def test_legacy_record_not_silently_accepted():
    original = fixture()
    current = deepcopy(original)
    del original["schema"]

    assert not runtime_compatible(original, current)
