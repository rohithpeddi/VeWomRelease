"""
DataLoader package for VideoWorldModelsOOD.

Provides PNR-annotated video segment datasets for all supported datasets.

Usage::

    from dataloader import CaptainCookPNRDataset, HoloAssistPNRDataset, OopsPNRDataset

    dataset = CaptainCookPNRDataset(
        pnr_annotations_path="dataloader/annotations/captaincook/captaincook_pnr.json",
        frames_root="/path/to/VideoWorldOOD/pnr_frames/captaincook",
    )
    sample = dataset[0]
    # sample["frames"]     -> Tensor (T, C, H, W)
    # sample["pnr_index"]  -> int
    # sample["pnr_frame"]  -> Tensor (C, H, W)
"""

# Lazy imports (PEP 562): the dataset classes pull in torch/PIL, which are not
# always available (and not needed) for lightweight consumers such as
# ``video_id_filter`` or the sync/compile scripts.  Importing a dataset name
# (``from dataloader import OopsPNRDataset``) still works and loads torch on
# demand, while ``import dataloader.datasets.video_id_filter`` stays torch-free.
_LAZY_IMPORTS = {
    "PNRSegmentDataset": ".datasets.pnr_dataset",
    "SegmentInfo": ".datasets.pnr_dataset",
    "build_segment_dir_name": ".datasets.pnr_dataset",
    "CaptainCookPNRDataset": ".datasets.captaincook_dataset",
    "HoloAssistPNRDataset": ".datasets.holoassist_dataset",
    "OopsPNRDataset": ".datasets.oops_dataset",
}

__all__ = list(_LAZY_IMPORTS.keys())


def __getattr__(name):
    module_path = _LAZY_IMPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    module = import_module(module_path, __name__)
    return getattr(module, name)


def __dir__():
    return sorted(__all__)
