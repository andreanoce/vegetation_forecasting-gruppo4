"""Identita scientifica del runtime e inventario diagnostico completo."""

import importlib.metadata
import platform
import sys
from pathlib import Path

import numpy as np
import torch

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


SCHEMA = "greenearthnet.runtime_identity.v2"

# Dipendenze operative di requirements.txt.
# Jupyter e JupyterLab non fanno parte della pipeline scientifica.
ROOT_PACKAGES = (
    "numpy", "pandas", "scipy", "scikit-learn",
    "matplotlib", "seaborn", "pyyaml", "tqdm",
    "torch", "packaging",
)


def package_versions(distributions, roots=ROOT_PACKAGES):
    """Inventario completo e chiusura delle dipendenze operative."""
    installed = {}
    inventory = []

    for dist in distributions:
        name = dist.metadata.get("Name")
        if not name:
            continue

        key = canonicalize_name(name)
        installed.setdefault(key, []).append(dist)
        inventory.append(f"{key}=={dist.version}")

    pending = [Requirement(name) for name in roots]
    visited = set()
    critical = {}

    while pending:
        req = pending.pop()
        name = canonicalize_name(req.name)
        extras = tuple(sorted(req.extras))
        key = (name, extras)

        if key in visited:
            continue
        visited.add(key)

        candidates = installed.get(name, [])

        if not candidates:
            raise ValueError(
                f"Dipendenza operativa mancante: {name}"
            )

        # Piu' copie installate (comune su Colab: sistema + pip): Python importa
        # la prima trovata su sys.path, che e' la prima restituita da distributions().
        active = candidates[0]
        critical[name] = active.version

        for dist in (active,):
            for dependency in dist.requires or ():
                child = Requirement(dependency)

                if child.marker is None or any(
                    child.marker.evaluate({"extra": extra})
                    for extra in ("", *extras)
                ):
                    pending.append(child)

    return (
        sorted(f"{k}=={v}" for k, v in critical.items()),
        sorted(inventory),
    )


def runtime_identity(device="cpu"):
    critical, inventory = package_versions(
        importlib.metadata.distributions()
    )

    accelerator = {"backend": device}

    if device == "cuda":
        index = torch.cuda.current_device()
        accelerator.update(
            gpu=torch.cuda.get_device_name(index),
            capability=list(torch.cuda.get_device_capability(index)),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
        )

    return dict(
        schema=SCHEMA,
        python=platform.python_version(),
        executable=str(Path(sys.executable).absolute()),
        system=platform.system(),
        machine=platform.machine(),
        torch=str(torch.__version__),
        numpy=str(np.__version__),
        accelerator=accelerator,
        packages=critical,
        packages_all=inventory,
    )


def runtime_compatible(recorded, current):
    """Consente differenze soltanto nell'inventario non operativo."""
    for record in (recorded, current):
        if not isinstance(record, dict):
            return False
        if record.get("schema") != SCHEMA:
            return False
        if not isinstance(record.get("packages_all"), list):
            return False
        if not record.get("packages"):
            return False

    scientific = lambda record: {
        k: v for k, v in record.items()
        if k != "packages_all"
    }

    return scientific(recorded) == scientific(current)
