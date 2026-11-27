"""
Contract tests for the Cosmos3 plugin ports — no weights needed.

Torch-free tests (prompt schema, projection lookup, effectiveness
verdicts) always run; tensor-shape tests skip without torch. Run on
any machine:

    python -m pytest models/vid_gen/plugins/cosmos_plugins/tests -q
"""

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT))

torch = pytest.importorskip("torch", reason="tensor tests need torch") \
    if "--torch-only" in sys.argv else None
try:
    import torch  # noqa: F811
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


# ---------------------------------------------------------------------------
# Prompt schema (official formats verified against the weights assets)
# ---------------------------------------------------------------------------

class TestJsonPrompt:
    def _build(self, **overrides):
        from models.vid_gen.cosmos3_prompt import build_json_prompt
        kwargs = dict(text="The person stirs the batter.", width=832,
                      height=480, fps=16.0, duration_s=12.8)
        kwargs.update(overrides)
        return json.loads(build_json_prompt(**kwargs))

    def test_official_metadata_formats(self):
        p = self._build()
        assert p["resolution"] == {"W": 832, "H": 480}
        assert p["aspect_ratio"] == "16,9"          # comma form
        assert p["duration"] == "13s"               # compact form
        assert isinstance(p["fps"], int)
        assert isinstance(p["transitions"], list)

    def test_text_passes_verbatim(self):
        p = self._build()
        assert p["context"] == "The person stirs the batter."
        assert p["temporal_caption"] == "The person stirs the batter."

    def test_actions_use_mmss_ranges(self):
        p = self._build(intent_events=[
            {"phrase": "pick up whisk", "start": 0.0, "end": 0.25},
            {"phrase": "stir batter", "start": 0.25, "end": 1.0},
        ])
        assert p["actions"][0] == {
            "time": "0:00-0:03", "description": "pick up whisk",
        }
        assert p["actions"][1]["time"] == "0:03-0:13"


# ---------------------------------------------------------------------------
# Gen-pathway projection lookup (verified names: add_k_proj/norm_added_k)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_TORCH,
                    reason="plugin modules import torch")
class TestProjectionLookup:
    def test_finds_add_k_proj_and_norm(self):
        from models.vid_gen.plugins.cosmos_plugins.dual_stream import (
            find_gen_key_projection,
        )

        class FakeAttn:
            add_k_proj = staticmethod(lambda x: ("gen", x))
            norm_added_k = staticmethod(lambda x: x)
            to_k = staticmethod(lambda x: ("und", x))  # must NOT win

        proj, norm = find_gen_key_projection(FakeAttn())
        assert proj is not None and proj(7) == ("gen", 7)
        assert norm is not None

    def test_never_falls_back_to_und_projection(self):
        from models.vid_gen.plugins.cosmos_plugins.dual_stream import (
            find_gen_key_projection,
        )

        class UndOnlyAttn:
            # Only understanding-pathway names present.
            to_k = staticmethod(lambda x: x)
            norm_k = staticmethod(lambda x: x)

        proj, _norm = find_gen_key_projection(UndOnlyAttn())
        assert proj is None  # wrong-stream fallback would be silent


# ---------------------------------------------------------------------------
# Per-mode effectiveness verdicts
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_TORCH,
                    reason="plugin modules import torch")
class TestEffectiveness:
    def _bachvid(self, mode, cached=0, injected=0, cache_size=0):
        from models.vid_gen.plugins.cosmos_plugins.bachvid_cosmos import (
            CosmosBachVidPlugin,
        )
        p = CosmosBachVidPlugin({"enabled": True})
        p._mode = mode
        p.cached_entries = cached
        p.injected_calls = injected
        p._kv_cache = {i: None for i in range(cache_size)}
        return p.effectiveness()

    def test_bachvid_inject_mode_needs_injections(self):
        # A carried-over cache with zero injections must NOT pass.
        rep = self._bachvid("inject", cached=0, injected=0, cache_size=40)
        assert rep["effective"] is False

    def test_bachvid_cache_mode_passes_on_caching(self):
        rep = self._bachvid("cache", cached=12)
        assert rep["effective"] is True and rep.get("legit_skip")

    def test_memalign_guide_needs_updates_or_real_gate_rejection(self):
        from models.vid_gen.plugins.cosmos_plugins.memalign_cosmos import (
            CosmosMemAlignPlugin,
        )
        p = CosmosMemAlignPlugin({"enabled": True, "mode": "guide"})
        p._chunk_idx = 2
        p.bank_puts = 10          # bank capture alone must NOT pass
        p.guided_updates = 0
        assert p.effectiveness()["effective"] is False
        # Probes that ran but captured ZERO features = broken capture,
        # NOT a gate outcome — must stay ineffective.
        p.probes_run = 3
        p.probe_features_captured = 0
        assert p.effectiveness()["effective"] is False
        # Real captured features fully rejected by the gate pass WITH
        # an explicit calibration flag.
        p.probe_features_captured = 120
        p.gate_rejections = 3
        rep = p.effectiveness()
        assert rep["effective"] is True and "gate" in rep["legit_skip"]
        # And actual guided updates pass cleanly.
        p.guided_updates = 2
        assert p.effectiveness()["effective"] is True

    def test_tedio_effective_iff_recorded(self):
        from models.vid_gen.plugins.cosmos_plugins.tedio_cosmos import (
            CosmosTeDiOPlugin,
        )
        p = CosmosTeDiOPlugin({"enabled": True})
        p.recorded_calls = 0
        assert p.effectiveness()["effective"] is False
        p.recorded_calls = 5
        assert p.effectiveness()["effective"] is True


# ---------------------------------------------------------------------------
# Config resolution (torch-free)
# ---------------------------------------------------------------------------

class TestCosmosConfig:
    def test_child_config_selects_cosmos_and_native_backend(self):
        """The V2V driver reads scripts.run.backend and
        scripts.generation_v2v.models — the child config must land its
        overrides on exactly those keys (a backend key under
        generation_v2v would be silently ignored)."""
        import configs as cfg_mod

        saved_path = cfg_mod._EXPLICIT_CONFIG_PATH
        saved_base = cfg_mod._BASE_CONFIG
        try:
            cfg_mod.set_config_path(
                str(REPO_ROOT / "configs" / "generation"
                    / "generation_pragya_cosmos.yaml"))
            cfg = cfg_mod.load_base_config()
            scripts = cfg["scripts"]
            assert scripts["generation_v2v"]["models"] == ["cosmos3_super"]
            assert scripts["run"]["backend"] == "native"
            assert scripts["generation"]["models"] == []
            # Parent inheritance intact.
            assert "plugins_cosmos3" in cfg["generation"]
        finally:
            cfg_mod._EXPLICIT_CONFIG_PATH = saved_path
            cfg_mod._BASE_CONFIG = saved_base


# ---------------------------------------------------------------------------
# Stack: skip reporting + per-chunk reset
# ---------------------------------------------------------------------------

class TestStack:
    def test_deregistered_plugins_skip_loudly(self):
        from models.vid_gen.plugins import create_plugin_stack
        s = create_plugin_stack(
            {"riflex": {"enabled": True}}, arch="cosmos3",
        )
        assert s.skipped_names == ["riflex"]
        assert s.effectiveness_report()["riflex"]["skip_reason"]

    def test_setup_resets_telemetry(self):
        from models.vid_gen.plugins.cosmos_plugins.stack import (
            CosmosPluginStack,
        )
        s = CosmosPluginStack([])
        s._mutated_steps = {"tedio": 7}
        s.setup(pipe=object())
        assert s._mutated_steps == {}

    def test_parse_layers_keys(self):
        from models.vid_gen.plugins.cosmos_plugins.stack import (
            CosmosPluginStack,
        )
        assert CosmosPluginStack._parse_block_idx(
            "layers.17.self_attn.processor") == 17
        assert CosmosPluginStack._parse_block_idx(
            "blocks.3.attn1.processor") == 3


# ---------------------------------------------------------------------------
# vLLM output normalization (torch import required by the module)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_TORCH,
                    reason="vllm_omni_backend imports torch")
class TestOutputNormalizer:
    """Official v0.26 output forms must never be miscounted as a
    one-frame video (they raise AFTER an expensive generation)."""

    def _norm(self, output):
        from models.vid_gen.vllm_omni_backend import (
            normalize_output_frames,
        )
        return normalize_output_frames(output)

    def test_flat_frame_list_passthrough(self):
        import numpy as np
        frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(33)]
        assert len(self._norm(frames)) == 33

    def test_singleton_list_wrapping_5d_batch(self):
        import numpy as np
        video = np.zeros((1, 33, 8, 8, 3), dtype=np.uint8)  # (B,T,H,W,C)
        out = self._norm([video])          # images=[video_batch]
        assert out is not None and len(out) == 33

    def test_4d_channels_first(self):
        import numpy as np
        video = np.zeros((33, 3, 8, 8), dtype=np.uint8)     # (T,C,H,W)
        out = self._norm(video)
        assert len(out) == 33 and out[0].shape == (8, 8, 3)

    def test_nested_frame_list(self):
        import numpy as np
        frames = [[np.zeros((8, 8, 3), dtype=np.uint8)] * 33]
        assert len(self._norm(frames)) == 33

    def test_dict_and_attr_carriers(self):
        import numpy as np
        video = np.zeros((33, 8, 8, 3), dtype=np.uint8)
        assert len(self._norm({"images": [video]})) == 33

        class Carrier:
            images = [video]
        assert len(self._norm(Carrier())) == 33

    def test_multi_sample_batch_rejected(self):
        import numpy as np
        video = np.zeros((2, 33, 8, 8, 3), dtype=np.uint8)  # B=2
        assert self._norm(video) is None   # caller must slice, not guess

    def test_unrecognized_returns_none(self):
        assert self._norm(object()) is None
        assert self._norm(None) is None

    def test_channel_first_temporal_5d(self):
        import numpy as np
        video = np.zeros((1, 3, 33, 16, 16), dtype=np.float32)
        out = self._norm(video)            # (1,C,T,H,W) — NOT 3 frames
        assert out is not None and len(out) == 33
        assert out[0].shape == (16, 16, 3)

    def test_channel_first_temporal_4d(self):
        import numpy as np
        video = np.zeros((3, 33, 16, 16), dtype=np.float32)  # (C,T,H,W)
        out = self._norm(video)
        assert len(out) == 33 and out[0].shape == (16, 16, 3)

    def test_list_of_torch_frame_tensors(self):
        frames = [torch.zeros(3, 16, 16) for _ in range(33)]  # (C,H,W)
        out = self._norm(frames)
        assert len(out) == 33 and out[0].shape == (16, 16, 3)

    def test_float_minus1_1_converted_to_0_1(self):
        import numpy as np
        video = np.full((33, 16, 16, 3), -1.0, dtype=np.float32)
        video[0] = 1.0
        out = self._norm(video)
        stacked = np.stack(out)
        # export_to_video multiplies by 255 — [-1,1] must become [0,1].
        assert float(stacked.min()) >= 0.0
        assert abs(float(stacked[0].max()) - 1.0) < 1e-6
        assert abs(float(stacked[1].min()) - 0.0) < 1e-6

    def test_nonzero_uint8_converted_to_unit_floats(self):
        # export_to_video multiplies EVERY numpy frame by 255 — uint8
        # left untouched would wrap (200 -> 56). Official contract:
        # integer frames become float32/255.
        import numpy as np
        video = np.full((33, 16, 16, 3), 200, dtype=np.uint8)
        out = self._norm(video)
        assert out[0].dtype == np.float32
        assert abs(float(out[0].max()) - 200 / 255) < 1e-6

    def test_short_channels_last_videos(self):
        # (1,16,16,3) must be ONE frame, never 16 frames of (16,3,1).
        import numpy as np
        for t in (1, 3, 4):
            video = np.zeros((t, 16, 16, 3), dtype=np.float32)
            out = self._norm(video)
            assert len(out) == t and out[0].shape == (16, 16, 3), \
                f"T={t} misclassified"

    def test_3x3_channel_first_video(self):
        # (3,3,H,W) previously rejected as ambiguous — resolves as a
        # 3-frame (T,C,H,W) video.
        import numpy as np
        video = np.zeros((3, 3, 16, 16), dtype=np.float32)
        out = self._norm(video)
        assert len(out) == 3 and out[0].shape == (16, 16, 3)

    def test_raw_3d_single_frame(self):
        import numpy as np
        out = self._norm(np.zeros((16, 16, 3), dtype=np.float32))
        assert len(out) == 1 and out[0].shape == (16, 16, 3)
        out = self._norm(np.zeros((3, 16, 16), dtype=np.float32))
        assert len(out) == 1 and out[0].shape == (16, 16, 3)

    def test_tensor_origin_prefers_channel_first(self):
        # Torch convention: (C,T,H,W) official rule first, then
        # (T,C,H,W); a (1,16,16,3) tensor still falls back to
        # channels-last (1 frame).
        out = self._norm(torch.zeros(33, 3, 16, 16))
        assert len(out) == 33 and out[0].shape == (16, 16, 3)
        out = self._norm(torch.zeros(1, 16, 16, 3))
        assert len(out) == 1 and out[0].shape == (16, 16, 3)

    def test_tensor_c1hw_is_one_rgb_frame(self):
        # (3,1,H,W): official (C,T,H,W) → ONE RGB frame, never three
        # grayscale frames.
        out = self._norm(torch.zeros(3, 1, 16, 16))
        assert len(out) == 1 and out[0].shape == (16, 16, 3)

    def test_tensor_5d_bcthw_short(self):
        # (1,3,4,H,W) = (B,C,T,H,W): 4 RGB frames — the batch squeeze
        # must not destroy the channel/time evidence.
        out = self._norm(torch.zeros(1, 3, 4, 16, 16))
        assert len(out) == 4 and out[0].shape == (16, 16, 3)

    def test_bf16_video_tensor_and_frame_list(self):
        # Cosmos3 is BF16-only and numpy has no bfloat16 — conversion
        # must go through .float() (official exporter behavior), never
        # raise "Got unsupported ScalarType BFloat16".
        import numpy as np
        # 7 frames: unambiguous (7 is not a channel-like size — a
        # (4,3,H,W) tensor legitimately reads as C=4/T=3 under the
        # official channels-first rule).
        video = torch.zeros(7, 3, 16, 16, dtype=torch.bfloat16)
        out = self._norm(video)
        assert len(out) == 7 and out[0].shape == (16, 16, 3)
        assert out[0].dtype == np.float32
        frames = [torch.zeros(3, 16, 16, dtype=torch.bfloat16)
                  for _ in range(7)]
        out = self._norm(frames)
        assert len(out) == 7 and out[0].shape == (16, 16, 3)

    def test_short_5d_layouts_resolved_before_squeeze(self):
        import numpy as np
        # (1,3,16,16,3) tensor: the B,C,T,H,W reading would mean W=3 —
        # the B,T,H,W,C reading (3 RGB frames) must win.
        out = self._norm(torch.zeros(1, 3, 16, 16, 3))
        assert len(out) == 3 and out[0].shape == (16, 16, 3)
        # (1,3,4,16,16) numpy: (B,C,T,H,W) → 4 RGB frames, never
        # 3 frames of (16,16,4).
        out = self._norm(np.zeros((1, 3, 4, 16, 16), dtype=np.float32))
        assert len(out) == 4 and out[0].shape == (16, 16, 3)

    def test_tensor_floats_mapped_unconditionally(self):
        # vLLM tensor convention is [-1,1] ALWAYS: an all-nonnegative
        # tensor must not be exported dark by a sign heuristic.
        import numpy as np
        out = self._norm(torch.zeros(4, 3, 16, 16))          # value 0.0
        assert abs(float(np.stack(out).mean()) - 0.5) < 1e-6
        out = self._norm(torch.full((4, 3, 16, 16), 0.5))    # value 0.5
        assert abs(float(np.stack(out).mean()) - 0.75) < 1e-6
        # numpy floats keep the observation heuristic ([0,1] stays).
        out = self._norm(np.full((4, 16, 16, 3), 0.5, dtype=np.float32))
        assert abs(float(np.stack(out).mean()) - 0.5) < 1e-6

    def test_video_audio_tuple(self):
        import numpy as np
        video = np.zeros((33, 16, 16, 3), dtype=np.uint8)
        audio = np.zeros((2, 24000), dtype=np.float32)  # stereo wave
        assert len(self._norm((video, audio))) == 33
        assert len(self._norm((video, None))) == 33
        # A genuine 2-frame LIST is still a 2-frame video.
        two_frames = [np.zeros((16, 16, 3), dtype=np.uint8)] * 2
        assert len(self._norm(two_frames)) == 2


# ---------------------------------------------------------------------------
# Tensor-shape contracts (torch required)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
class TestDualStreamShapes:
    def test_gen_video_span_exact(self):
        from models.vid_gen.plugins.cosmos_plugins.dual_stream import (
            gen_video_span,
        )
        seq = torch.zeros(6 * 10, 32)  # 6 latent frames x 10 tokens
        span = gen_video_span(seq, 6, 10, lambda m: None, "t")
        assert span == (0, 60)

    def test_gen_video_span_rejects_short(self):
        from models.vid_gen.plugins.cosmos_plugins.dual_stream import (
            gen_video_span,
        )
        seq = torch.zeros(50, 32)
        assert gen_video_span(seq, 6, 10, lambda m: None, "t") is None

    def test_tedio_processor_preserves_tuple(self):
        from models.vid_gen.plugins.cosmos_plugins.tedio_cosmos import (
            CosmosTeDiOAttnProcessor, CosmosTeDiOPlugin,
        )
        plugin = CosmosTeDiOPlugin({"enabled": True})
        plugin.should_record = False
        proc = CosmosTeDiOAttnProcessor(
            lambda attn, u, g, r: (u + 1, g + 1), plugin, 0,
        )
        und, gen = torch.zeros(4, 8), torch.zeros(6, 8)
        out = proc(None, und, gen, None)
        assert isinstance(out, tuple) and len(out) == 2
        assert torch.equal(out[1], gen + 1)

    def test_memalign_pooled_keys_use_kv_heads(self):
        """Super GQA geometry: add_k_proj outputs kv_heads x head_dim
        (8 x 128 = 1024), NOT num_attention_heads x head_dim (64 x 128).
        The reshape must use KV heads and norm must apply post-reshape."""
        from models.vid_gen.plugins.cosmos_plugins.memalign_cosmos import (
            CosmosMemAlignKeyProcessor, CosmosMemAlignPlugin,
        )

        plugin = CosmosMemAlignPlugin({"enabled": True, "probe_heads": 4,
                                       "spatial_pool": 1})
        plugin.spatial_tokens_per_frame = 10
        plugin.num_latent_frames = 6
        plugin.context_latent_frames = 2
        plugin._chunk_idx = 1

        norm_shapes = []

        class FakeAttn:
            num_key_value_heads = 8
            head_dim = 128
            num_attention_heads = 64

            @staticmethod
            def add_k_proj(x):
                return torch.zeros(*x.shape[:-1], 1024)  # kv_heads*head_dim

            @staticmethod
            def norm_added_k(x):
                norm_shapes.append(tuple(x.shape))
                return x

        proc = CosmosMemAlignKeyProcessor(lambda *a: (None, None),
                                          plugin, 2)
        gen_seq = torch.zeros(60, 5120)
        feats = proc._pooled_keys(FakeAttn(), gen_seq, region="gen",
                                  grad=False)
        assert feats is not None
        # 4 latent gen frames x 10 tokens, 4-of-8 probe heads x 128.
        assert feats.shape == (40, 4 * 128)
        # norm saw the post-reshape per-head layout.
        assert norm_shapes and norm_shapes[0][-1] == 128 \
            and norm_shapes[0][-2] == 8

    def test_bachvid_processor_preserves_tuple_when_inactive(self):
        from models.vid_gen.plugins.cosmos_plugins.bachvid_cosmos import (
            CosmosBachVidCacheProcessor, CosmosBachVidPlugin,
        )
        plugin = CosmosBachVidPlugin({"enabled": True})
        plugin._mode = "inactive"
        proc = CosmosBachVidCacheProcessor(
            lambda attn, u, g, r: (u, g), plugin, 0,
        )
        und, gen = torch.zeros(4, 8), torch.zeros(6, 8)
        out = proc(None, und, gen, None)
        assert isinstance(out, tuple) and len(out) == 2
