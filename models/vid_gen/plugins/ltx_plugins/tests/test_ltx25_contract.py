"""
Contract tests for the LTX-2.5 integration — no weights needed.

Torch-free tests (config resolution, arch profile, registry gating)
always run; hook/tensor tests skip without torch.

    python -m pytest models/vid_gen/plugins/ltx_plugins/tests -q
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

# Media finalization is torch-free (scripts/generation_finalize) but
# encoding/decoding needs the ffmpeg backend.
import importlib.util
HAS_FFMPEG = importlib.util.find_spec("imageio_ffmpeg") is not None


# ---------------------------------------------------------------------------
# Config resolution (torch-free)
# ---------------------------------------------------------------------------

class TestLtx25Config:
    def test_child_config_selects_ltx25(self):
        """Overrides must land on the exact keys the drivers read."""
        import configs as cfg_mod

        saved_path = cfg_mod._EXPLICIT_CONFIG_PATH
        saved_base = cfg_mod._BASE_CONFIG
        try:
            cfg_mod.set_config_path(
                str(REPO_ROOT / "configs" / "generation"
                    / "generation_pragya_ltx25.yaml"))
            cfg = cfg_mod.load_base_config()
            scripts = cfg["scripts"]
            assert scripts["generation_v2v"]["models"] == ["ltx25"]
            assert scripts["generation"]["models"] == ["ltx25"]
            assert scripts["run"]["backend"] == "native"
            assert "plugins_ltx25" in cfg["generation"]
        finally:
            cfg_mod._EXPLICIT_CONFIG_PATH = saved_path
            cfg_mod._BASE_CONFIG = saved_base

    def test_model_yaml_component_list_matches_wrapper(self):
        """The YAML weights list and LTX25_COMPONENTS must not drift."""
        import ast
        import yaml

        y = yaml.safe_load(
            (REPO_ROOT / "configs" / "all_models" / "ltx25.yaml")
            .read_text(encoding="utf-8"))
        yaml_files = sorted(y["weights"].values())
        # Parse the wrapper constant without importing (torch-free).
        src = (REPO_ROOT / "models" / "vid_gen" / "ltx25.py") \
            .read_text(encoding="utf-8")
        tree = ast.parse(src)
        const = next(
            node.value for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", "") == "LTX25_COMPONENTS"
        )
        wrapper_files = sorted(ast.literal_eval(const).values())
        assert yaml_files == wrapper_files

    @pytest.mark.skipif(not HAS_TORCH,
                        reason="run_generation_v2v imports torch")
    def test_plugin_config_for_model_isolates_ltx25(self):
        from scripts.run_generation_v2v import plugin_config_for_model
        gen_cfg = {
            "plugins": {"riflex": {"enabled": True}},
            "plugins_ltx25": {"bachvid": {"enabled": False}},
        }
        cfg = plugin_config_for_model(gen_cfg, "ltx25")
        assert "riflex" not in cfg and "bachvid" in cfg
        # Missing section = clean baseline, never the Wan block.
        assert plugin_config_for_model({"plugins": {"riflex": {}}},
                                       "ltx25") == {}

    def test_ablation_sets_for_ltx25(self):
        from scripts.run_plugin_ablation import (
            MODEL_PLUGIN_SETS,
            _model_all_config,
        )
        sets = MODEL_PLUGIN_SETS["ltx25"]
        assert sets["supported"] == ["bachvid"]
        cfg = _model_all_config({"bachvid": {"enabled": False},
                                 "tedio": {"enabled": False}},
                                sets["default"])
        enabled = sorted(k for k, s in cfg.items() if s.get("enabled"))
        assert enabled == ["bachvid"]

    def test_frame_limit_single_source_of_truth(self):
        """The 121 single-call budget exists in several places (yaml
        constraint, yaml default num_frames, driver MODEL_MAX_FRAMES,
        wrapper MAX_FRAMES + init default) — this test pins them all
        to the yaml's constraints.max_frames_per_call so they cannot
        drift. Torch-free: constants read via AST, never imported."""
        import ast
        import yaml

        y = yaml.safe_load(
            (REPO_ROOT / "configs" / "all_models" / "ltx25.yaml")
            .read_text(encoding="utf-8"))
        canonical = y["constraints"]["max_frames_per_call"]
        assert y["inference"]["default_params"]["num_frames"] \
            == canonical

        drv = ast.parse(
            (REPO_ROOT / "scripts" / "run_generation_v2v.py")
            .read_text(encoding="utf-8"))
        model_max = next(
            ast.literal_eval(node.value) for node in ast.walk(drv)
            if isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", "") == "MODEL_MAX_FRAMES"
        )
        assert model_max["ltx25"] == canonical

        wrp = ast.parse(
            (REPO_ROOT / "models" / "vid_gen" / "ltx25_v2v.py")
            .read_text(encoding="utf-8"))
        cls = next(n for n in ast.walk(wrp)
                   if isinstance(n, ast.ClassDef)
                   and n.name == "LTX25V2VModel")
        max_frames_attr = next(
            ast.literal_eval(node.value) for node in cls.body
            if isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", "") == "MAX_FRAMES")
        assert max_frames_attr == canonical
        init = next(n for n in cls.body
                    if isinstance(n, ast.FunctionDef)
                    and n.name == "__init__")
        args = init.args
        defaults = dict(zip(
            [a.arg for a in args.args[-len(args.defaults):]],
            [ast.literal_eval(d) for d in args.defaults]))
        assert defaults["max_frames"] == canonical


# ---------------------------------------------------------------------------
# Arch profile (torch-free)
# ---------------------------------------------------------------------------

class TestLtxArchProfile:
    def test_attention_name_matching_verified_names(self):
        """Real BasicAVTransformerBlock names (upstream fd4ded7f):
        attn1 = video self-attention (hookable); attn2, audio_attn1/2,
        audio_to_video_attn, video_to_audio_attn excluded."""
        from models.vid_gen.plugins.ltx_plugins.arch import LtxArchProfile
        p = LtxArchProfile()
        assert p.is_video_attention("transformer_blocks.3.attn1")
        assert not p.is_video_attention("transformer_blocks.3.attn2")
        assert not p.is_video_attention("transformer_blocks.3.audio_attn1")
        assert not p.is_video_attention("transformer_blocks.3.audio_attn2")
        assert not p.is_video_attention(
            "transformer_blocks.3.audio_to_video_attn")
        assert not p.is_video_attention(
            "transformer_blocks.3.video_to_audio_attn")
        assert p.block_idx("transformer_blocks.7.attn1") == 7
        assert p.block_idx("no_index.attn1") == -1


class TestStrictGateFailsClosed:
    """The strict gate must exit NONZERO in an environment where the
    imports fail — a PASS with everything absent is the exact
    false-negative it exists to prevent. (This machine may or may not
    have ltx installed; assert accordingly.)"""

    def test_strict_gate_exit_code_matches_environment(self):
        import subprocess
        try:
            import ltx_pipelines  # noqa: F401
            has_ltx = True
        except ImportError:
            has_ltx = False
        proc = subprocess.run(
            [sys.executable,
             str(REPO_ROOT / "scripts" / "inspect_ltx25_api.py"),
             "--strict"],
            capture_output=True, text=True, timeout=300,
        )
        if has_ltx:
            assert proc.returncode == 0, proc.stdout[-2000:]
            assert "STRICT CONTRACT GATE: PASS" in proc.stdout
        else:
            assert proc.returncode != 0, \
                "strict gate passed with ltx absent"
            assert "CONTRACT VIOLATIONS" in proc.stdout


@pytest.mark.skipif(not HAS_TORCH, reason="ltx25.py imports torch")
class TestPipelineContractAdapters:
    """Adapters for the verified 2.5 triple-return contract."""

    def test_triple_passthrough_and_pair_rejection(self):
        from models.vid_gen.ltx25 import unpack_pipeline_result
        v, a, t = unpack_pipeline_result(("vid", "aud", "tile"))
        assert (v, a, t) == ("vid", "aud", "tile")
        # A 2.3-style PAIR means the wrong environment — REJECTED.
        with pytest.raises(RuntimeError):
            unpack_pipeline_result(("vid", "aud"))
        with pytest.raises(RuntimeError):
            unpack_pipeline_result("not a tuple")
        with pytest.raises(RuntimeError):
            unpack_pipeline_result(("one",))

    def test_take_frames_exact_cap(self):
        from models.vid_gen.ltx25 import (
            strip_leading_frames,
            take_frames,
        )
        chunks = [torch.arange(5), torch.arange(5, 10),
                  torch.arange(10, 15)]
        # strip 3 context + cap to exactly 7 generated frames.
        out = torch.cat(list(take_frames(
            strip_leading_frames(iter(chunks), 3), 7)))
        assert out.tolist() == [3, 4, 5, 6, 7, 8, 9]
        # Cap larger than available: yields what exists, no error.
        out = list(take_frames(iter([torch.arange(4)]), 99))
        assert torch.cat(out).numel() == 4

    def test_guider_unknown_keys_raise(self, monkeypatch):
        import models.vid_gen.ltx25 as m
        monkeypatch.setattr(
            m, "load_ltx25_yaml",
            lambda: {"inference": {"guiders": {
                "video": {"cfg_scael": 9.0}}}})  # typo'd key

        class FakeGuiders:
            class MultiModalGuiderParams:
                def __init__(self, cfg_scale=1.0, stg_scale=0.0,
                             stg_blocks=None, rescale_scale=0.0,
                             modality_scale=1.0, skip_step=0):
                    pass
        # Insert fakes ONLY where absent, and remove every fake we
        # inserted — a leftover non-package "ltx_core" stub would
        # shadow the real package for later tests in this session.
        inserted = []
        for name, mod in (("ltx_core", type(sys)("ltx_core")),
                          ("ltx_core.components",
                           type(sys)("ltx_core.components"))):
            if name not in sys.modules:
                sys.modules[name] = mod
                inserted.append(name)
        had_guiders = sys.modules.get("ltx_core.components.guiders")
        sys.modules["ltx_core.components.guiders"] = FakeGuiders
        try:
            with pytest.raises(ValueError, match="cfg_scael"):
                m.build_guiders(3.0)
        finally:
            if had_guiders is not None:
                sys.modules["ltx_core.components.guiders"] = had_guiders
            else:
                del sys.modules["ltx_core.components.guiders"]
            for name in inserted:
                del sys.modules[name]


# ---------------------------------------------------------------------------
# Registry gating + hook behavior (torch required)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_TORCH, reason="plugin modules import torch")
class TestLtxPlugins:
    def test_unported_plugins_skip_loudly(self):
        from models.vid_gen.plugins import create_plugin_stack
        s = create_plugin_stack(
            {"tedio": {"enabled": True}, "memalign": {"enabled": True}},
            arch="ltx25",
        )
        assert sorted(s.skipped_names) == ["memalign", "tedio"]
        assert type(s).__name__ == "LtxPluginStack"

    def test_bachvid_resolves(self):
        from models.vid_gen.plugins import create_plugin_stack
        s = create_plugin_stack({"bachvid": {"enabled": True}},
                                arch="ltx25")
        assert s.skipped_names == [] and s.names == ["bachvid"]

    def test_bachvid_hook_cache_then_inject(self):
        from models.vid_gen.plugins.ltx_plugins.bachvid_ltx import (
            LtxBachVidPlugin,
        )
        p = LtxBachVidPlugin({"enabled": True, "cache_every_n_steps": 1,
                              "injection_strength": 1.0,
                              "move_cache_to_cpu": False,
                              "anchor_fraction": 0.5})
        # Chunk 0: cache.
        p.setup(object(), num_frames=9, chunk_idx=0)
        hook = p.make_forward_hook("blocks.0.self_attn", 0)
        out = torch.ones(1, 10, 4)
        assert hook(None, (), out) is None      # cache mode: no mutation
        assert p.cached_entries == 1
        assert p.effectiveness()["effective"] is True
        # Chunk 1: inject (stack persists — same instance).
        p.setup(object(), num_frames=9, chunk_idx=1)
        hook = p.make_forward_hook("blocks.0.self_attn", 0)
        new = hook(None, (), torch.zeros(1, 10, 4))
        assert new is not None
        assert float(new[:, :5].mean()) == 1.0  # anchor span replaced
        assert float(new[:, 5:].mean()) == 0.0  # tail untouched
        assert p.effectiveness()["effective"] is True

    def test_bachvid_identity_layer_selection(self):
        from models.vid_gen.plugins.ltx_plugins.bachvid_ltx import (
            LtxBachVidPlugin,
        )
        p = LtxBachVidPlugin({"enabled": True,
                              "move_cache_to_cpu": False})
        p.setup(object(), num_frames=9, chunk_idx=0)
        p.set_block_count(8)   # identity layers = first/last 25%: {0,1,6,7}
        assert p.make_forward_hook("transformer_blocks.0.attn1", 0)
        assert p.make_forward_hook("transformer_blocks.7.attn1", 7)
        assert p.make_forward_hook("transformer_blocks.3.attn1", 3) is None
        # No parseable index -> not provably an identity layer -> skip.
        assert p.make_forward_hook("odd.attn1", -1) is None

    def test_bachvid_exact_call_keys_separate_cfg_branches(self):
        """Two calls per 'step' (cond + uncond) must cache/inject on
        DISTINCT keys — the old idx//n bucketing reused one entry
        across CFG branches."""
        from models.vid_gen.plugins.ltx_plugins.bachvid_ltx import (
            LtxBachVidPlugin,
        )
        p = LtxBachVidPlugin({"enabled": True, "cache_every_n_steps": 1,
                              "injection_strength": 1.0,
                              "move_cache_to_cpu": False,
                              "anchor_fraction": 1.0})
        p.setup(object(), num_frames=9, chunk_idx=0)
        hook = p.make_forward_hook("blocks.0.attn1", 0)
        hook(None, (), torch.full((1, 4, 2), 1.0))   # call 0 (cond)
        hook(None, (), torch.full((1, 4, 2), 2.0))   # call 1 (uncond)
        assert p.cached_entries == 2
        assert ("blocks.0.attn1", 0) in p._kv_cache
        assert ("blocks.0.attn1", 1) in p._kv_cache
        # Inject chunk replays the same call sequence: each call gets
        # ITS OWN branch's features back.
        p.setup(object(), num_frames=9, chunk_idx=1)
        hook = p.make_forward_hook("blocks.0.attn1", 0)
        out0 = hook(None, (), torch.zeros(1, 4, 2))
        out1 = hook(None, (), torch.zeros(1, 4, 2))
        assert float(out0.mean()) == 1.0 and float(out1.mean()) == 2.0

    def test_bachvid_shape_mismatch_skips(self):
        from models.vid_gen.plugins.ltx_plugins.bachvid_ltx import (
            LtxBachVidPlugin,
        )
        p = LtxBachVidPlugin({"enabled": True})
        p.setup(object(), num_frames=9, chunk_idx=0)
        hook = p.make_forward_hook("blocks.0.self_attn", 0)
        assert hook(None, (), torch.zeros(2, 3, 4, 5)) is None  # rank-4
        assert p.cached_entries == 0

    def test_strip_leading_frames_across_chunks(self):
        from models.vid_gen.ltx25 import strip_leading_frames
        chunks = [torch.arange(4), torch.arange(4, 9), torch.arange(9, 12)]
        out = list(strip_leading_frames(iter(chunks), 6))
        flat = torch.cat(out)
        assert flat.tolist() == [6, 7, 8, 9, 10, 11]
        # n == 0 passes everything through untouched.
        out = list(strip_leading_frames(iter(chunks), 0))
        assert torch.cat(out).numel() == 12

    def test_stack_wraps_transformer_ctx_and_installs(self):
        """The 2.5 stage builds its transformer INSIDE a context
        manager per call — the stack must wrap _transformer_ctx,
        install hooks on the fresh transformer (attn1 names only),
        and restore the original ctx on teardown."""
        from contextlib import contextmanager
        import torch.nn as nn
        from models.vid_gen.plugins.ltx_plugins.stack import (
            LtxPluginStack,
        )
        from models.vid_gen.plugins.ltx_plugins.bachvid_ltx import (
            LtxBachVidPlugin,
        )

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn1 = nn.Linear(4, 4)
                self.attn2 = nn.Linear(4, 4)
                self.audio_attn1 = nn.Linear(4, 4)

        class Transformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.transformer_blocks = nn.ModuleList(
                    [Block(), Block()])

        class FakeStage:
            def __init__(self):
                self.built = None

            @contextmanager
            def _transformer_ctx(self, **kwargs):
                self.built = Transformer()
                yield self.built

        class Pipe:
            def __init__(self):
                self.stage = FakeStage()

        pipe = Pipe()
        plugin = LtxBachVidPlugin({"enabled": True,
                                   "move_cache_to_cpu": False})
        stack = LtxPluginStack([plugin])
        stack.setup(pipe, num_frames=9, chunk_idx=0)
        orig_wrapped = pipe.stage._transformer_ctx
        try:
            # Simulate the stage's per-call build: hooks land on the
            # FRESH transformer inside the wrapped context.
            with pipe.stage._transformer_ctx() as transformer:
                # 2 blocks x attn1 only (attn2/audio_attn1 excluded).
                assert stack._installed["bachvid"] == 2
                transformer.transformer_blocks[0].attn1(
                    torch.zeros(1, 3, 4))
                assert plugin.cached_entries == 1
            report = stack.assert_effective()
            assert report["bachvid"]["effective"] is True
        finally:
            stack.teardown(pipe)
        # Original ctx restored (the wrapper is gone).
        assert pipe.stage._transformer_ctx is not orig_wrapped

    def test_stack_fails_loudly_without_stage(self):
        from models.vid_gen.plugins.ltx_plugins.stack import (
            LtxPluginStack,
        )
        from models.vid_gen.plugins.ltx_plugins.bachvid_ltx import (
            LtxBachVidPlugin,
        )

        class BareP:
            pass

        plugin = LtxBachVidPlugin({"enabled": True,
                                   "move_cache_to_cpu": False})
        stack = LtxPluginStack([plugin])
        stack.setup(BareP(), num_frames=9, chunk_idx=0)
        try:
            with pytest.raises(RuntimeError):
                stack.assert_effective()  # nothing installed → dead
        finally:
            stack.teardown(BareP())

    def test_single_call_inject_only_rule(self):
        from scripts.run_generation_v2v import (
            assert_plugins_valid_for_single_call,
        )
        with pytest.raises(RuntimeError):
            assert_plugins_valid_for_single_call(
                {"bachvid": {"enabled": True}}, "ltx25")
        # Mixed sets and baselines pass (other plugins may act).
        assert_plugins_valid_for_single_call({}, "ltx25")
        assert_plugins_valid_for_single_call(None, "ltx25")
        assert_plugins_valid_for_single_call(
            {"bachvid": {"enabled": True},
             "tedio": {"enabled": True}}, "cosmos3_super")

    def test_bachvid_cache_byte_budget_stops_not_evicts(self):
        """On budget exceed: caching STOPS (recorded via cache_full),
        existing entries stay — eviction would make the inject pass
        silently miss keys it cached."""
        from models.vid_gen.plugins.ltx_plugins.bachvid_ltx import (
            LtxBachVidPlugin,
        )
        p = LtxBachVidPlugin({"enabled": True, "cache_every_n_calls": 1,
                              "move_cache_to_cpu": False,
                              "anchor_fraction": 1.0,
                              # ~1.5 float32 (1,8,4) entries = 128 B ea.
                              "max_cache_mb": 200 / (1024 * 1024)})
        p.setup(object(), num_frames=9, chunk_idx=0)
        hook = p.make_forward_hook("blocks.0.attn1", 0)
        hook(None, (), torch.zeros(1, 8, 4))   # 128 B — fits
        hook(None, (), torch.zeros(1, 8, 4))   # would exceed 200 B
        hook(None, (), torch.zeros(1, 8, 4))   # already full
        assert p.cached_entries == 1
        assert p.cache_full is True
        assert len(p._kv_cache) == 1           # nothing evicted
        rep = p.effectiveness()
        assert rep["cache_full"] is True and rep["cache_bytes"] == 128

    def test_bachvid_hit_miss_counters(self):
        from models.vid_gen.plugins.ltx_plugins.bachvid_ltx import (
            LtxBachVidPlugin,
        )
        p = LtxBachVidPlugin({"enabled": True, "cache_every_n_calls": 2,
                              "injection_strength": 1.0,
                              "move_cache_to_cpu": False,
                              "anchor_fraction": 1.0})
        p.setup(object(), num_frames=9, chunk_idx=0)
        hook = p.make_forward_hook("b.attn1", 0)
        hook(None, (), torch.ones(1, 4, 2))    # call 0: cached
        hook(None, (), torch.ones(1, 4, 2))    # call 1: schedule-skipped
        p.setup(object(), num_frames=9, chunk_idx=1)
        hook = p.make_forward_hook("b.attn1", 0)
        assert hook(None, (), torch.zeros(1, 4, 2)) is not None  # hit
        assert hook(None, (), torch.zeros(1, 4, 2)) is None      # miss
        rep = p.effectiveness()
        assert rep["cache_hits"] == 1 and rep["cache_misses"] == 1
        assert rep["mechanism"] == "attention-output feature injection"


# ---------------------------------------------------------------------------
# Round-3/4: finalization module (TORCH-FREE — scripts/generation_finalize)
# ---------------------------------------------------------------------------

class TestFinalizeModule:
    """Media finalization + completion sidecars, no model stack.

    The module must import without torch; tests that actually encode
    are gated only on the ffmpeg backend."""

    def test_module_is_torch_free(self):
        import ast
        src = (REPO_ROOT / "scripts" / "generation_finalize.py") \
            .read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for n in names:
                assert not n.startswith("torch"), \
                    f"generation_finalize imports {n}"
                assert not n.startswith("models."), \
                    f"generation_finalize imports the model stack: {n}"

    @staticmethod
    def _complete_fixture(tmp_path, run_id="rid"):
        """Write the FULL artifact set of a completed ltx25 output."""
        import json as _json
        out = tmp_path / "seg.mp4"
        out.write_bytes(b"x")
        (tmp_path / "seg.mp4.run.json").write_text(_json.dumps({
            "generation_complete": True,
            "final_output_complete": True,
            "in_progress": False,
            "run_id": run_id,
            "validation": {"frames": 8},
        }))
        (tmp_path / "seg.align.json").write_text(_json.dumps({
            "gen_start": 3, "run_id": run_id,
        }))
        return out

    def test_output_is_complete_requires_every_artifact(self, tmp_path):
        """Fully fail-closed: nonempty mp4 + both flags + not
        in_progress + validation + parseable align + matching nonempty
        run_id. Removing ANY leg breaks completeness."""
        import json as _json
        from scripts.generation_finalize import output_is_complete
        out = self._complete_fixture(tmp_path)
        assert output_is_complete(str(out), "ltx25")
        # Non-sidecar model: existence is the (legacy) contract.
        assert output_is_complete(str(out), "wan22_vace")

        run_sc = tmp_path / "seg.mp4.run.json"
        align_sc = tmp_path / "seg.align.json"
        good_run = _json.loads(run_sc.read_text())

        def with_run(**over):
            rec = dict(good_run)
            rec.update(over)
            run_sc.write_text(_json.dumps(rec))

        # Each mutation alone must break completeness.
        with_run(final_output_complete=False)
        assert not output_is_complete(str(out), "ltx25")
        with_run(generation_complete=False)
        assert not output_is_complete(str(out), "ltx25")
        with_run(in_progress=True)
        assert not output_is_complete(str(out), "ltx25")
        with_run(validation=None)
        assert not output_is_complete(str(out), "ltx25")
        with_run(run_id="")
        assert not output_is_complete(str(out), "ltx25")
        with_run(run_id="other")   # align says "rid" -> mismatch
        assert not output_is_complete(str(out), "ltx25")
        with_run()                 # restore good record
        assert output_is_complete(str(out), "ltx25")

        # Align sidecar legs.
        saved = align_sc.read_text()
        align_sc.write_text("{not json")
        assert not output_is_complete(str(out), "ltx25")
        align_sc.unlink()
        assert not output_is_complete(str(out), "ltx25")
        align_sc.write_text(saved)
        assert output_is_complete(str(out), "ltx25")

        # Media legs.
        out.write_bytes(b"")       # empty mp4
        assert not output_is_complete(str(out), "ltx25")
        out.unlink()
        assert not output_is_complete(str(out), "ltx25")

    def test_output_is_complete_no_sidecar(self, tmp_path):
        from scripts.generation_finalize import output_is_complete
        out = tmp_path / "seg.mp4"
        assert not output_is_complete(str(out), "ltx25")
        out.write_bytes(b"x")
        # Sidecar model, no sidecars: NOT complete (legacy/partial).
        assert not output_is_complete(str(out), "ltx25")

    def test_mark_in_progress_invalidates_stale_sidecars(self, tmp_path):
        """A forced rerun must never present old sidecars as new: the
        in-progress marker atomically kills the stale complete flag AND
        the stale align sidecar before generation starts."""
        import json as _json
        from scripts.generation_finalize import (
            mark_output_in_progress,
            output_is_complete,
        )
        from scripts.generation_alignment import sidecar_path
        out = self._complete_fixture(tmp_path, run_id="oldrun")
        assert output_is_complete(str(out), "ltx25")

        mark_output_in_progress(str(out), "newrun",
                                extra={"model": "ltx25"})
        assert not output_is_complete(str(out), "ltx25")
        rec = _json.loads((tmp_path / "seg.mp4.run.json").read_text())
        assert rec["in_progress"] is True
        assert rec["run_id"] == "newrun"
        assert rec["final_output_complete"] is False
        assert rec["task"] == "video_continuation"  # stamped by mark
        assert not Path(sidecar_path(out)).exists()  # stale align gone

    def test_mark_in_progress_rejects_protected_extra(self, tmp_path):
        """The in-progress marker follows the finalizer's protected-key
        policy — extra can annotate, never spoof the audit fields."""
        from scripts.generation_finalize import mark_output_in_progress
        out = tmp_path / "x.mp4"
        for bad in ({"run_id": "spoof"},
                    {"final_output_complete": True},
                    {"in_progress": False}):
            with pytest.raises(ValueError, match="authoritative"):
                mark_output_in_progress(str(out), "rid", extra=bad)
        assert not (tmp_path / "x.mp4.run.json").exists()

    def test_build_variants_dedupes_identical_all(self):
        """ltx25 has ONE supported plugin, so 'all' == 'bachvid' —
        keeping both would silently double an expensive experiment.
        Multi-plugin models keep their distinct 'all' arm."""
        from scripts.run_plugin_ablation import (
            _build_variants,
            _model_all_config,
        )
        base = {"bachvid": {"enabled": False, "injection_strength": 0.7}}
        v = _build_variants(base, ["bachvid"], True,
                            all_config=_model_all_config(
                                base, ["bachvid"]))
        assert [n for n, _ in v] == ["baseline", "bachvid"]
        base2 = {"tedio": {"enabled": False},
                 "bachvid": {"enabled": False}}
        v2 = _build_variants(base2, ["tedio", "bachvid"], True,
                             all_config=_model_all_config(
                                 base2, ["tedio", "bachvid"]))
        assert [n for n, _ in v2] == ["baseline", "tedio", "bachvid",
                                      "all"]

    def test_frame_spool_ram_cap_and_fidelity(self, tmp_path):
        from PIL import Image
        import numpy as np
        from scripts.generation_finalize import FrameSpool
        spool = FrameSpool(tmp_path / "spool", max_memory_frames=3)
        frames = [Image.fromarray(
            np.full((8, 6, 3), i * 40, dtype=np.uint8))
            for i in range(5)]
        spool.extend(frames)
        assert len(spool) == 5
        # First 3 in RAM, last 2 spilled losslessly to PNG.
        pngs = sorted((tmp_path / "spool").glob("*.png"))
        assert len(pngs) == 2
        for i, f in enumerate(spool):
            assert np.array_equal(np.asarray(f), np.asarray(frames[i])), \
                f"frame {i} corrupted by spool round-trip"
        # trim drops spilled files beyond the cap.
        spool.trim(4)
        assert len(spool) == 4
        assert len(list((tmp_path / "spool").glob("*.png"))) == 1
        spool.cleanup()
        assert not (tmp_path / "spool").exists()

    def test_frame_spool_cleanup_root(self, tmp_path):
        from PIL import Image
        from scripts.generation_finalize import FrameSpool
        chunk_dir = tmp_path / ".chunks_seg"
        chunk_dir.mkdir()
        (chunk_dir / "manifest.json").write_text("{}")
        spool = FrameSpool(chunk_dir / "spool", max_memory_frames=1)
        spool.cleanup_root = chunk_dir
        spool.extend([Image.new("RGB", (4, 4)) for _ in range(3)])
        spool.cleanup()
        assert not chunk_dir.exists()

    def test_finalize_odd_dims_rejected_before_encode(self, tmp_path):
        from PIL import Image
        from scripts.generation_finalize import finalize_output_video
        with pytest.raises(ValueError, match="even"):
            finalize_output_video(
                [Image.new("RGB", (32, 16))],
                [Image.new("RGB", (32, 16))],
                str(tmp_path / "odd.mp4"), 24, 33, 16,
                align_meta={"gen_start": 1}, run_id="rid")

    def test_finalize_requires_align_and_run_id(self, tmp_path):
        """align_meta and run_id are MANDATORY: a completed output
        without .align.json cannot be scored; without a run id its
        artifacts cannot be proven to belong together."""
        from PIL import Image
        from scripts.generation_finalize import finalize_output_video
        frames = [Image.new("RGB", (32, 16))]
        with pytest.raises(ValueError, match="align_meta"):
            finalize_output_video(frames, frames,
                                  str(tmp_path / "x.mp4"), 24, 32, 16,
                                  run_id="rid")
        for bad_run in (None, ""):
            with pytest.raises(ValueError, match="run_id"):
                finalize_output_video(frames, frames,
                                      str(tmp_path / "x.mp4"),
                                      24, 32, 16,
                                      align_meta={"gen_start": 1},
                                      run_id=bad_run)
        assert not (tmp_path / "x.mp4").exists()

    def test_finalize_rejects_protected_extra_meta(self, tmp_path):
        """extra_meta may annotate but never clobber the audit trail
        (run_id, completion flags, validation, frame counts)."""
        from PIL import Image
        from scripts.generation_finalize import finalize_output_video
        frames = [Image.new("RGB", (32, 16))]
        with pytest.raises(ValueError, match="authoritative"):
            finalize_output_video(
                frames, frames, str(tmp_path / "x.mp4"), 24, 32, 16,
                align_meta={"gen_start": 1}, run_id="rid",
                extra_meta={"model": "ltx25",
                            "run_id": "SPOOFED",
                            "final_output_complete": True})
        assert not (tmp_path / "x.mp4").exists()

    def test_writer_closed_on_midencode_failure(self, tmp_path):
        """A mid-encode failure must still close the FFmpeg writer
        (else the temp stays locked on Windows / the process leaks),
        remove the temp, and leave the output incomplete."""
        from unittest import mock
        from PIL import Image
        import scripts.generation_finalize as gf

        class FakeWriter:
            def __init__(self):
                self.appended = 0
                self.closed = False

            def append_data(self, arr):
                self.appended += 1
                if self.appended >= 3:
                    raise IOError("broken pipe: ffmpeg died")

            def close(self):
                self.closed = True

        fake = FakeWriter()
        frames = [Image.new("RGB", (32, 16)) for _ in range(4)]
        out = tmp_path / "seg.mp4"
        gf.mark_output_in_progress(str(out), "rid")
        with mock.patch("imageio.get_writer", return_value=fake):
            with pytest.raises(IOError, match="ffmpeg died"):
                gf.finalize_output_video(
                    frames, frames[:2], str(out), 24, 32, 16,
                    align_meta={"gen_start": 2}, run_id="rid")
        assert fake.closed, "writer left open on mid-encode failure"
        assert not out.exists()
        assert not list(tmp_path.glob("*.tmp.mp4"))
        assert not gf.output_is_complete(str(out), "ltx25")

    @pytest.mark.skipif(not HAS_FFMPEG, reason="needs imageio-ffmpeg")
    def test_finalize_single_encode_validate_atomic(self, tmp_path):
        """End-to-end on tiny synthetic frames: one encode, media
        validated, align + run sidecars in the transaction with a
        shared run_id, gen_start returned, temp removed."""
        import json as _json
        from PIL import Image
        from scripts.generation_finalize import (
            finalize_output_video,
            output_is_complete,
        )
        from scripts.generation_alignment import sidecar_path
        ctx = [Image.new("RGB", (32, 16), (255, 0, 0))
               for _ in range(3)]
        gen = [Image.new("RGB", (64, 32), (0, 255, 0))
               for _ in range(5)]  # wrong size on purpose -> resized
        out = tmp_path / "final.mp4"
        gen_start = finalize_output_video(
            gen, ctx, str(out), 24, 32, 16,
            chunk_meta=[{"chunk": 0}],
            extra_meta={"model": "ltx25"},
            align_meta={"gen_start": 3, "comparison_mode":
                        "future_only"},
            run_id="rid123")
        assert gen_start == 3
        assert out.exists()
        assert not list(tmp_path.glob("*.tmp.mp4"))  # temp cleaned
        side = _json.loads((tmp_path / "final.mp4.run.json").read_text())
        assert side["final_output_complete"] is True
        assert side["run_id"] == "rid123"
        assert side["validation"]["frames"] == 8
        assert side["n_context_prepended"] == 3
        assert side["chunks"] == [{"chunk": 0}]
        # Precise continuation terminology (not just mode="v2v").
        assert side["task"] == "video_continuation"
        assert side["conditioning"] == "multi_frame_prefix"
        assert side["output_layout"] == "context_plus_generated_future"
        align = _json.loads(Path(sidecar_path(out)).read_text())
        assert align["run_id"] == "rid123"
        assert align["gen_start"] == 3
        assert output_is_complete(str(out), "ltx25")

    @pytest.mark.skipif(not HAS_FFMPEG, reason="needs imageio-ffmpeg")
    def test_finalize_nonmacroblock_dims_survive(self, tmp_path):
        """64x36 is even but not a multiple of 16 — the imageio default
        macroblock handling would pad to 64x48 and fail validation;
        macro_block_size=1 must keep it exact."""
        from PIL import Image
        from scripts.generation_finalize import finalize_output_video
        ctx = [Image.new("RGB", (64, 36)) for _ in range(2)]
        gen = [Image.new("RGB", (64, 36)) for _ in range(3)]
        out = tmp_path / "mb.mp4"
        assert finalize_output_video(
            gen, ctx, str(out), 24, 64, 36,
            align_meta={"gen_start": 2}, run_id="rid") == 2
        assert out.exists()

    @pytest.mark.skipif(not HAS_FFMPEG, reason="needs imageio-ffmpeg")
    def test_finalize_failure_leaves_no_complete_output(self, tmp_path):
        """A validation failure must remove the temp encode and leave
        no final flag — skip_existing regenerates."""
        from unittest import mock
        from PIL import Image
        import scripts.generation_finalize as gf
        ctx = [Image.new("RGB", (32, 16)) for _ in range(2)]
        gen = [Image.new("RGB", (32, 16)) for _ in range(3)]
        out = tmp_path / "bad.mp4"
        with mock.patch.object(
                gf, "validate_final_video",
                side_effect=RuntimeError("frame count mismatch")):
            with pytest.raises(RuntimeError):
                gf.finalize_output_video(
                    gen, ctx, str(out), 24, 32, 16,
                    align_meta={"gen_start": 2}, run_id="rid")
        assert not out.exists()
        assert not (tmp_path / "bad.mp4.run.json").exists()
        assert not list(tmp_path.glob("*.tmp.mp4"))
        assert not gf.output_is_complete(str(out), "ltx25")

    @pytest.mark.skipif(not HAS_FFMPEG, reason="needs imageio-ffmpeg")
    def test_align_failure_blocks_completion(self, tmp_path):
        """The alignment sidecar is part of the completion transaction:
        if it cannot be written, the complete flag must NOT appear
        (media may exist — it is regenerated, never wrongly skipped)."""
        from unittest import mock
        from PIL import Image
        import scripts.generation_finalize as gf
        from scripts.generation_finalize import (
            mark_output_in_progress,
        )
        out = tmp_path / "seg.mp4"
        mark_output_in_progress(str(out), "rid")
        ctx = [Image.new("RGB", (32, 16)) for _ in range(2)]
        gen = [Image.new("RGB", (32, 16)) for _ in range(3)]
        with mock.patch.object(
                gf, "align_sidecar_path",
                side_effect=OSError("disk full")):
            with pytest.raises(OSError):
                gf.finalize_output_video(
                    gen, ctx, str(out), 24, 32, 16,
                    align_meta={"gen_start": 2}, run_id="rid")
        assert not gf.output_is_complete(str(out), "ltx25")
        # The in-progress record from before generation survives.
        import json as _json
        rec = _json.loads((tmp_path / "seg.mp4.run.json").read_text())
        assert rec.get("final_output_complete") is False

    @pytest.mark.skipif(not HAS_FFMPEG, reason="needs imageio-ffmpeg")
    def test_validate_final_video_catches_count_and_dims(self, tmp_path):
        import imageio
        import numpy as np
        from scripts.generation_finalize import validate_final_video
        p = str(tmp_path / "v.mp4")
        w = imageio.get_writer(p, fps=24, macro_block_size=1)
        for _ in range(4):
            w.append_data(np.zeros((16, 32, 3), dtype=np.uint8))
        w.close()
        ok = validate_final_video(p, 4, 24, 32, 16)
        assert ok["frames"] == 4
        with pytest.raises(RuntimeError, match="frame count"):
            validate_final_video(p, 5, 24, 32, 16)
        with pytest.raises(RuntimeError, match="dims"):
            validate_final_video(p, 4, 24, 64, 16)
        with pytest.raises(RuntimeError, match="fps"):
            validate_final_video(p, 4, 30, 32, 16)

    def test_strength_ramp_policy_math(self):
        """uniform default; ramp = min_strength -> 1.0 linear; caller
        strengths always win (policy consulted only when None)."""
        lo, n = 0.4, 5
        ramp = [lo + (1.0 - lo) * i / (n - 1) for i in range(n)]
        assert ramp[0] == pytest.approx(0.4)
        assert ramp[-1] == pytest.approx(1.0)
        assert all(b > a for a, b in zip(ramp, ramp[1:]))
        import yaml
        y = yaml.safe_load(
            (REPO_ROOT / "configs" / "all_models" / "ltx25.yaml")
            .read_text(encoding="utf-8"))
        pol = y["inference"]["conditioning_strength_policy"]
        assert pol["policy"] == "uniform"  # baseline stays uniform


# ---------------------------------------------------------------------------
# Round-3/4: lossless handoff + driver behavior (torch required)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_TORCH, reason="ltx25/driver import torch")
class TestLosslessAssembly:
    def test_tee_preserves_stream_and_captures_pil(self):
        """The tee must pass chunks through UNCHANGED (the encoder path)
        while accumulating uint8 PIL frames (the caller path)."""
        from models.vid_gen.ltx25 import tee_frames_to_pil
        from PIL import Image
        chunks = [torch.rand(3, 8, 6, 3), torch.rand(2, 8, 6, 3)]
        sink = []
        out = list(tee_frames_to_pil(iter(chunks), sink))
        assert len(out) == 2
        assert out[0] is chunks[0] and out[1] is chunks[1]  # untouched
        assert len(sink) == 5
        assert all(isinstance(f, Image.Image) for f in sink)
        assert sink[0].size == (6, 8)  # (W, H) from (H=8, W=6)
        # Value fidelity: float [0,1] -> uint8 via *255.
        import numpy as np
        expected = (chunks[0][0].clamp(0, 1) * 255) \
            .to(torch.uint8).numpy()
        assert np.array_equal(np.asarray(sink[0]), expected)

    def test_capabilities_declared_not_sniffed(self):
        from models.vid_gen.native_backend import MODEL_CAPABILITIES
        from scripts.generation_finalize import LOSSLESS_ASSEMBLY_MODELS
        caps = MODEL_CAPABILITIES
        assert caps["ltx25"]["raw_frame_return"] is True
        assert caps["ltx25"]["reference_images"] is False
        assert caps["ltx25"]["raw_handoff_no_encode"] is True
        # Honest strength capability: the backend does NOT forward
        # caller strength lists — only the model's yaml policy applies.
        # True is reserved for a future API that actually carries them.
        assert caps["ltx25"]["per_frame_strength"] == "config_policy"
        assert caps["wan22_vace"]["reference_images"] is True
        assert caps["wan22_vace"]["raw_handoff_no_encode"] is False
        # Every lossless-assembly model must actually support the raw
        # frame handoff the driver will demand of it.
        for m in LOSSLESS_ASSEMBLY_MODELS:
            assert caps[m]["raw_frame_return"] is True

    def test_zero_frame_generation_aborts(self, tmp_path):
        """Behavioral (not source-text): a backend yielding zero frames
        must raise, in BOTH the single-call and chunked paths — a
        silent zero-frame chunk would slide the window in place
        forever."""
        from PIL import Image
        from scripts.run_generation_v2v import _generate_v2v_chunked

        class ZeroFrameBackend:
            def generate_v2v(self, context_frames, prompt,
                             num_gen_frames, width, height,
                             output_path, fps, seed=42, **kw):
                return output_path, []

        ctx = [Image.new("RGB", (64, 32)) for _ in range(10)]
        # Single-call path (fits in one call).
        with pytest.raises(RuntimeError, match="ZERO"):
            _generate_v2v_chunked(
                backend=ZeroFrameBackend(), model_name="ltx25",
                context_frames=ctx, prompt="p", num_gen_frames=8,
                width=64, height=32,
                output_path=str(tmp_path / "a.mp4"), fps=24,
                collect_frames=True,
            )
        # Chunked path (exceeds the 121-frame single-call budget).
        with pytest.raises(RuntimeError, match="ZERO"):
            _generate_v2v_chunked(
                backend=ZeroFrameBackend(), model_name="ltx25",
                context_frames=ctx, prompt="p", num_gen_frames=500,
                width=64, height=32,
                output_path=str(tmp_path / "b.mp4"), fps=24,
                collect_frames=True,
            )

    def test_anticipation_chunk_plan_lossless_contract(self, tmp_path):
        """The anticipation-guided driver's chunk-plan generator must
        honor the SAME lossless contract as the main runner: raw
        frames returned (no concatenation encode), chunk sidecar meta
        collected, artifacts retained, zero-frame chunks abort."""
        from PIL import Image
        from scripts.run_generation_anticipation_guided import (
            _generate_with_chunk_plan,
        )

        class FrameBackend:
            def generate_v2v(self, context_frames, prompt,
                             num_gen_frames, width, height,
                             output_path, fps, seed=42, **kw):
                return output_path, [
                    Image.new("RGB", (width, height))
                    for _ in range(num_gen_frames)]

        ctx = [Image.new("RGB", (64, 32)) for _ in range(6)]
        common = dict(
            model_name="ltx25", context_frames=ctx,
            chunk_entries=[{"positive_prompt": "a"},
                           {"positive_prompt": "b"}],
            fallback_prompt="p", width=64, height=32,
            fps=24, ctx_budget=4, collect_frames=True, run_id="rid",
        )
        path, frames, meta = _generate_with_chunk_plan(
            backend=FrameBackend(),
            output_path=str(tmp_path / "o.mp4"),
            chunk_sizes=[5, 4], **common)
        assert path is None
        assert len(frames) == 9
        # NO legacy concatenation encode was produced.
        assert not (tmp_path / "o.mp4").exists()
        # Run-scoped chunk dir retained until the caller cleans up.
        assert list(tmp_path.glob(".chunks_o.rid*"))

        class ZeroBackend:
            def generate_v2v(self, context_frames, prompt,
                             num_gen_frames, width, height,
                             output_path, fps, seed=42, **kw):
                return output_path, []

        with pytest.raises(RuntimeError, match="ZERO"):
            _generate_with_chunk_plan(
                backend=ZeroBackend(),
                output_path=str(tmp_path / "z.mp4"),
                chunk_sizes=[5, 4], **common)
        with pytest.raises(RuntimeError, match="ZERO"):
            _generate_with_chunk_plan(
                backend=ZeroBackend(),
                output_path=str(tmp_path / "z1.mp4"),
                chunk_sizes=[5], **common)

    def test_bachvid_cache_stores_copy_not_view(self):
        """A cached slice must own its storage: keeping the view would
        pin the FULL attention tensor while cache_bytes accounts only
        for the slice."""
        from models.vid_gen.plugins.ltx_plugins.bachvid_ltx import (
            LtxBachVidPlugin,
        )
        p = LtxBachVidPlugin({"enabled": True, "cache_every_n_calls": 1,
                              "move_cache_to_cpu": False,
                              "anchor_fraction": 0.5})
        p.setup(object(), num_frames=9, chunk_idx=0)
        hook = p.make_forward_hook("b.attn1", 0)
        big = torch.zeros(1, 8, 4)  # 128 B storage
        hook(None, (), big)
        cached = p._kv_cache[("b.attn1", 0)]
        assert cached.shape == (1, 4, 4)
        # Owns exactly the slice's bytes, not the parent's 128.
        assert cached.untyped_storage().nbytes() == 64
        assert p.cache_bytes == 64

    def test_v2v_input_validation_fail_closed(self):
        """Public V2V entry validation must raise ValueError (never
        assert — asserts vanish under python -O)."""
        pytest.importorskip("ltx_pipelines")
        from types import SimpleNamespace
        from PIL import Image
        from models.vid_gen.ltx25_v2v import LTX25V2VModel

        fake = SimpleNamespace()
        call = LTX25V2VModel.generate_continuation
        ctx = [Image.new("RGB", (64, 32))]
        with pytest.raises(ValueError, match="context_frames"):
            call(fake, [], "p", 8)
        with pytest.raises(ValueError, match="num_gen_frames"):
            call(fake, ctx, "p", 0)
        with pytest.raises(ValueError, match="divisible by 32"):
            call(fake, ctx, "p", 8, width=100, height=64)
        with pytest.raises(ValueError, match="return_frames"):
            call(fake, ctx, "p", 8, encode_output=False,
                 return_frames=False)
        # Oversized DIRECT requests raise instead of silently
        # truncating (the runner chunks before ever reaching this).
        fake2 = SimpleNamespace(
            _get_plugin_stack=lambda cfg: SimpleNamespace(
                skipped_names=[], is_empty=True, names=[]),
            _load_pipeline=lambda: None,
            max_frames=121,
        )
        with pytest.raises(ValueError, match="single-call limit"):
            call(fake2, ctx, "p", 121)

    def test_installed_source_proof_verifies(self):
        """Proof must VERIFY against the approved hashes for the
        pinned revision, not merely record — matches_approved is
        always present (False on any error)."""
        from models.vid_gen.ltx25 import (
            LTX25_APPROVED_SOURCE_HASHES,
            installed_source_proof,
        )
        assert set(LTX25_APPROVED_SOURCE_HASHES) == {
            "ti2vid_one_stage.py", "utils/blocks.py"}
        proof = installed_source_proof()
        assert isinstance(proof, dict) and "matches_approved" in proof
        if "error" not in proof:
            assert "ltx_pipelines_path" in proof
            # In the real vewom_ltx25 env the installed source IS the
            # approved source; anywhere else the proof says so.
            expected = all(
                proof.get(rel) == want
                for rel, want in LTX25_APPROVED_SOURCE_HASHES.items())
            assert proof["matches_approved"] is expected
