"""
Generation Dataset Factory.

Reads dataset configuration from ``generation.yaml`` and instantiates the
correct :class:`PNRSegmentDataset` subclass for each requested dataset.

Usage::

    from dataloader.generation_loader import get_generation_datasets

    datasets = get_generation_datasets(["captaincook", "holoassist", "oops"])
    for name, ds in datasets.items():
        print(f"{name}: {len(ds)} segments")
        sample = ds[0]
"""

from pathlib import Path
from typing import Dict, List, Optional

from .datasets.captaincook_dataset import CaptainCookPNRDataset
from .datasets.holoassist_dataset import HoloAssistPNRDataset
from .datasets.oops_dataset import OopsPNRDataset
from .datasets.pnr_dataset import PNRSegmentDataset

# Registry of supported datasets → their PNRSegmentDataset subclass
DATASET_CLASS_MAP = {
    "captaincook": CaptainCookPNRDataset,
    "holoassist": HoloAssistPNRDataset,
    "oops": OopsPNRDataset,
}

# Root of the dataloader package (for resolving relative annotation paths)
_DATALOADER_ROOT = Path(__file__).resolve().parent


def get_generation_datasets(
    dataset_names: Optional[List[str]] = None,
) -> Dict[str, PNRSegmentDataset]:
    """Instantiate PNR datasets for video generation.

    Reads paths from ``generation.yaml → datasets``.  If *dataset_names*
    is ``None``, all datasets in the config are loaded.

    Parameters
    ----------
    dataset_names : list of str, optional
        Dataset keys to load (e.g. ``["captaincook", "oops"]``).
        If ``None``, loads all datasets present in the config.

    Returns
    -------
    dict
        Mapping of dataset name → instantiated :class:`PNRSegmentDataset`.

    Raises
    ------
    ValueError
        If a requested dataset is not in :data:`DATASET_CLASS_MAP`.
    KeyError
        If a requested dataset is missing from ``generation.yaml``.
    """
    from configs import load_base_config

    cfg = load_base_config()
    datasets_cfg = cfg.get("datasets", {})

    if dataset_names is None:
        dataset_names = [
            name for name in datasets_cfg if name in DATASET_CLASS_MAP
        ]

    result = {}
    for name in dataset_names:
        if name not in DATASET_CLASS_MAP:
            raise ValueError(
                f"Unknown dataset {name!r}. "
                f"Available: {list(DATASET_CLASS_MAP.keys())}"
            )
        if name not in datasets_cfg:
            raise KeyError(
                f"Dataset {name!r} not found in generation.yaml → datasets."
            )

        ds_cfg = datasets_cfg[name]
        pnr_ann_path = _DATALOADER_ROOT / ds_cfg["pnr_annotations"]
        frames_root = ds_cfg["pnr_frames_root"]

        cls = DATASET_CLASS_MAP[name]
        result[name] = cls(
            pnr_annotations_path=str(pnr_ann_path),
            frames_root=frames_root,
            filter_missing_frames=True,
        )

    return result
