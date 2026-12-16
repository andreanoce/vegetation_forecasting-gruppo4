"""Verifica che il percorso esplicito abbia precedenza sul nome di una cartella."""
from unittest.mock import patch

import pytest

from run_evaluation import OFFICIAL_SPLITS, make_dataset
from src.config import resolve_dataset_folder


@pytest.mark.parametrize("split", OFFICIAL_SPLITS)
def test_external_folder_with_official_name(tmp_path, split):
    folder = tmp_path / split
    folder.mkdir()
    with patch("src.preprocessing.dataset.GreenEarthNetDataset") as dataset:
        make_dataset(split, folder, object())
    assert dataset.call_args.args == ("custom",)
    assert dataset.call_args.kwargs["data_dir"] == folder
    assert "allow_official_evaluation" not in dataset.call_args.kwargs


@pytest.mark.parametrize("split", OFFICIAL_SPLITS)
def test_official_folder_uses_official_loader(split):
    with patch("src.preprocessing.dataset.GreenEarthNetDataset") as dataset:
        make_dataset(split, resolve_dataset_folder(split), object())
    assert dataset.call_args.args == (split,)
    assert dataset.call_args.kwargs["allow_official_evaluation"] is True
