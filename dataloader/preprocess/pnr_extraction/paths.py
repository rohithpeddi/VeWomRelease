"""
Centralised path constants for the PNR extraction pipeline.

All scripts in this package import from here so that on-disk locations are
declared exactly once.

In-project layout
-----------------
dataloader/
    annotations/                                <- raw PNR JSONs (input)
        captaincook_pnr.json
        oops_pnr.json
    preprocess/pnr_extraction/                  <- this package
        paths.py                                (you are here)
        pnr_duration_stats.py
        sample_pnr_videos.py
        generate_video_context.py
        outputs/                                <- generated artifacts
            pnr_duration_*.png
            pnr_context_*.png
            malformed_pnr_steps.json
            sampled_pnr_videos.json
            context_manifest.json

External layout (data root lives outside the repo)
--------------------------------------------------
/path/to/VideoWorldOOD/
    segmented_videos/{CaptainCook,OOPS}/        <- input PNR clips
    video_context/{CaptainCook,OOPS}/           <- trimmed context clips
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# In-project paths
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
DATALOADER_ROOT = _HERE.parent.parent                  # dataloader/
ANNOTATIONS_DIR = DATALOADER_ROOT / "annotations"
OUTPUTS_DIR = _HERE / "outputs"

# Source PNR annotation JSONs (per dataset)
ANNOTATION_FILES = {
    "captaincook": ANNOTATIONS_DIR / "captaincook_pnr.json",
    "oops":        ANNOTATIONS_DIR / "oops_pnr.json",
}

# Generated outputs
SAMPLED_FILE   = OUTPUTS_DIR / "sampled_pnr_videos.json"
MALFORMED_FILE = OUTPUTS_DIR / "malformed_pnr_steps.json"
MANIFEST_FILE  = OUTPUTS_DIR / "context_manifest.json"

# ---------------------------------------------------------------------------
# External (OOD_DATA) paths -- override via environment if needed.
# ---------------------------------------------------------------------------
import os as _os

OOD_DATA_ROOT       = Path(_os.environ.get("OOD_DATA_ROOT", r"/path/to/VideoWorldOOD"))
SEG_VIDEOS_ROOT     = OOD_DATA_ROOT / "segmented_videos"
CONTEXT_VIDEOS_ROOT = OOD_DATA_ROOT / "video_context"

# Folder name on disk for each dataset key
DATASET_FOLDERS = {
    "captaincook": "CaptainCook",
    "oops":        "OOPS",
}
