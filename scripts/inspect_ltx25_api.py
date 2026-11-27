#!/usr/bin/env python
"""
Introspect the installed ltx-pipelines API for LTX-2.5 support.

Run on the Cluster LOGIN node (CPU, no weights needed) inside
vewom_ltx25 AFTER the pinned LTX-2 checkout is installed:

    ~/.conda/envs/vewom_ltx25/bin/python scripts/inspect_ltx25_api.py

The ltx25 wrappers subclass the ltx23 wrappers and were written
against the API this script reports — review its output BEFORE any
GPU run (the Cosmos3 lesson: verify the contract, never assume).

Sections (each guarded; one failure never hides the rest):
  1. package location + version/ref of the installed ltx_core /
     ltx_pipelines
  2. public pipeline classes + constructor signatures (does
     TI2VidOneStagePipeline still exist? does it take model_paths=?)
  3. ModelPaths — from_split signature / fields
  4. ImageConditioningInput fields (path / frame_idx / strength?)
  5. MultiModalGuiderParams fields; encode_video signature
  6. __call__ signature of the pipeline the wrappers use
"""

import inspect
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def make_guarded(violations, strict):
    """Section guard. In --strict mode a section failure IS a contract
    violation (an environment where the imports fail must never print
    PASS — that is the exact false-negative this gate exists to
    prevent)."""
    def guarded(fn, name="section"):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — report and continue
            print(f"  !! {name} failed: {type(e).__name__}: {e}")
            if strict:
                violations.append(f"{name}: {type(e).__name__}: {e}")
            return None
    return guarded


def _sig(obj, name):
    try:
        print(f"  {name}{inspect.signature(obj)}")
    except (TypeError, ValueError) as e:
        print(f"  {name}: <signature unavailable: {e}>")


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict", action="store_true",
        help="Contract-gate mode: exit NONZERO on any divergence from "
             "the verified 2.5 contract (missing model_paths "
             "constructor, non-triple __call__ return, transformers "
             "outside [5.8, 5.15)). Use in CI / pre-GPU checks.")
    args = parser.parse_args()
    violations = []
    guarded = make_guarded(violations, args.strict)

    section("0. Contract checks (strict gate)")

    def _contract():
        import transformers
        from packaging.version import Version
        v = Version(transformers.__version__)
        print(f"  transformers {v}", end=" ")
        if not (Version("5.8") <= v < Version("5.15")):
            violations.append(
                f"transformers {v} outside ltx-core's [5.8, 5.15)")
            print("VIOLATION")
        else:
            print("OK")

        from ltx_pipelines.utils.model_paths import ModelPaths
        if not callable(getattr(ModelPaths, "from_split", None)):
            violations.append("ModelPaths.from_split missing")
        from ltx_pipelines import TI2VidOneStagePipeline
        init_params = inspect.signature(
            TI2VidOneStagePipeline.__init__).parameters
        if "model_paths" not in init_params:
            violations.append(
                "TI2VidOneStagePipeline lacks model_paths= "
                "(2.3-era checkout)")
        ret = inspect.signature(
            TI2VidOneStagePipeline.__call__).return_annotation
        ret_str = str(ret)
        print(f"  __call__ return annotation: {ret_str}")
        # Verified 2.5 contract: tuple[Iterator, Audio, TilingConfig|None].
        # An ABSENT annotation is also a violation — "cannot verify"
        # must never read as "verified".
        if ret is inspect.Signature.empty:
            violations.append(
                "__call__ has no return annotation — the triple "
                "contract cannot be verified")
        elif ret_str.count(",") < 2:
            violations.append(
                f"__call__ returns a non-triple ({ret_str}) — the "
                f"ltx25 wrappers expect (video, audio, tiling)")

        # Installed-source VERIFICATION (not just recording): the
        # running files must hash to the approved values captured from
        # the validated install of the pinned revision. A mismatch
        # means the code under test is not the reviewed code.
        from models.vid_gen.ltx25 import (
            LTX25_APPROVED_SOURCE_HASHES,
            installed_source_proof,
        )
        proof = installed_source_proof()
        print(f"  installed source matches approved: "
              f"{proof.get('matches_approved')}")
        if not proof.get("matches_approved"):
            for rel, want in LTX25_APPROVED_SOURCE_HASHES.items():
                got = proof.get(rel, "<missing>")
                if got != want:
                    violations.append(
                        f"installed {rel} hash {got[:16]}… != approved "
                        f"{want[:16]}… (pinned fd4ded7f)")
            if "error" in proof:
                violations.append(
                    f"installed-source proof failed: {proof['error']}")
    guarded(_contract, "contract-checks")

    section("1. Packages")

    def _pkgs():
        import ltx_core
        import ltx_pipelines
        for mod in (ltx_core, ltx_pipelines):
            ver = getattr(mod, "__version__", "?")
            print(f"  {mod.__name__} {ver} @ {Path(mod.__file__).parent}")
        # Git ref of the editable checkout, if present.
        for mod in (ltx_pipelines,):
            root = Path(mod.__file__).resolve()
            for parent in root.parents:
                if (parent / ".git").exists():
                    head = (parent / ".git" / "HEAD").read_text().strip()
                    print(f"  checkout: {parent} HEAD={head}")
                    break
    guarded(_pkgs)

    section("2. Pipeline classes")

    def _pipelines():
        import ltx_pipelines
        names = [n for n in dir(ltx_pipelines)
                 if "pipeline" in n.lower() or n.endswith("Pipeline")]
        print(f"  exported: {names}")
        for n in names:
            cls = getattr(ltx_pipelines, n)
            if inspect.isclass(cls):
                _sig(cls.__init__, f"{n}.__init__")
    guarded(_pipelines)

    section("3. ModelPaths")

    def _model_paths():
        from ltx_pipelines.utils.model_paths import ModelPaths
        _sig(ModelPaths, "ModelPaths")
        for meth in ("from_split", "from_single", "from_checkpoint"):
            fn = getattr(ModelPaths, meth, None)
            if fn is not None:
                _sig(fn, f"ModelPaths.{meth}")
    guarded(_model_paths)

    section("4. ImageConditioningInput")

    def _cond():
        from ltx_pipelines.utils.args import ImageConditioningInput
        _sig(ImageConditioningInput, "ImageConditioningInput")
        fields = getattr(ImageConditioningInput, "__dataclass_fields__",
                         None)
        if fields:
            print(f"  fields: {list(fields)}")
    guarded(_cond)

    section("5. Guider params + encode_video")

    def _guiders():
        from ltx_core.components.guiders import MultiModalGuiderParams
        _sig(MultiModalGuiderParams, "MultiModalGuiderParams")
        from ltx_pipelines.utils.media_io import encode_video
        _sig(encode_video, "encode_video")
    guarded(_guiders)

    section("6. Wrapper-relevant __call__")

    def _call():
        import ltx_pipelines
        for name in ("TI2VidOneStagePipeline", "DistilledPipeline",
                     "TI2VidTwoStagesPipeline"):
            cls = getattr(ltx_pipelines, name, None)
            if cls is None:
                print(f"  {name}: ABSENT")
                continue
            _sig(cls.__call__, f"{name}.__call__")
    guarded(_call)

    print("\nReview against models/vid_gen/ltx25.py / ltx25_v2v.py — any "
          "divergence from the assumptions quoted in their docstrings "
          "must be fixed BEFORE GPU runs.")

    if violations:
        print(f"\nCONTRACT VIOLATIONS ({len(violations)}):")
        for v in violations:
            print(f"  - {v}")
        if args.strict:
            sys.exit(1)
    elif args.strict:
        print("\nSTRICT CONTRACT GATE: PASS")


if __name__ == "__main__":
    main()
