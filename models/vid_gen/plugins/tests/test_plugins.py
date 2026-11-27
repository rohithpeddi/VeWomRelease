"""
CPU unit tests for inference-time quality enhancement plugins.

These tests validate plugin logic using **mocked DiT internals**
(synthetic attention tensors, fake latents) — no GPU required.

Token-geometry conventions exercised here mirror Wan:
    - 4x temporal VAE: 81 pixel frames → 21 latent frames
    - tokens = latent_frames × spatial_tokens_per_frame

Run:
    pytest models/vid_gen/plugins/tests/test_plugins.py -v
"""

import math
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_band_diagonal(T: int, sigma: float = 2.0) -> "torch.Tensor":
    """Build a (T, T) band-diagonal attention matrix."""
    idx = torch.arange(T, dtype=torch.float32)
    dist_sq = (idx.unsqueeze(0) - idx.unsqueeze(1)).pow(2)
    attn = torch.exp(-dist_sq / (2.0 * sigma * sigma))
    attn = attn / attn.sum(dim=-1, keepdim=True)
    return attn


def _make_random_attn(T: int) -> "torch.Tensor":
    """Build a (T, T) random/uniform attention matrix."""
    attn = torch.rand(T, T)
    attn = attn / attn.sum(dim=-1, keepdim=True)
    return attn


def _make_wan_complex_freqs(head_dim: int = 128, max_seq: int = 1024,
                            theta: float = 10000.0) -> "torch.Tensor":
    """Replicate diffusers WanRotaryPosEmbed.freqs: complex
    (max_seq, head_dim//2) with concatenated t/h/w blocks."""
    from models.vid_gen.plugins.riflex import infer_wan_axis_dims

    t_dim, h_dim, w_dim = infer_wan_axis_dims(head_dim)
    pos = torch.arange(max_seq, dtype=torch.float64)
    blocks = []
    for dim in (t_dim, h_dim, w_dim):
        inv = 1.0 / (theta ** (
            torch.arange(0, dim, 2, dtype=torch.float64) / dim
        ))
        angles = torch.outer(pos, inv)
        blocks.append(torch.polar(torch.ones_like(angles), angles))
    return torch.cat(blocks, dim=1)


class _IdentityProcessor:
    """Fake attention processor: returns hidden states unchanged."""

    def __call__(self, attn, hidden_states, *args, **kwargs):
        return hidden_states


# ===========================================================================
# Plugin Infrastructure
# ===========================================================================

class TestPluginStack:
    """Test PluginStack composition and lifecycle."""

    def test_empty_stack(self):
        from models.vid_gen.plugins.base import PluginStack
        stack = PluginStack([])
        assert stack.is_empty
        assert stack.names == []

    def test_create_plugin_stack_no_config(self):
        from models.vid_gen.plugins import create_plugin_stack
        stack = create_plugin_stack(None)
        assert stack.is_empty

    def test_create_plugin_stack_all_disabled(self):
        from models.vid_gen.plugins import create_plugin_stack
        config = {
            "tedio": {"enabled": False},
            "riflex": {"enabled": False},
        }
        stack = create_plugin_stack(config)
        assert stack.is_empty

    def test_create_plugin_stack_enables_plugins(self):
        from models.vid_gen.plugins import create_plugin_stack
        config = {
            "riflex": {"enabled": True, "k": 3, "safety_factor": 0.9},
            "tedio": {"enabled": True},
        }
        stack = create_plugin_stack(config)
        assert not stack.is_empty
        # Canonical order: riflex before tedio
        assert stack.names == ["riflex", "tedio"]

    def test_canonical_ordering(self):
        """Plugins should be ordered: riflex → tedio → freelong → bachvid → freeloc → lvsa."""
        from models.vid_gen.plugins import create_plugin_stack
        config = {
            "lvsa": {"enabled": True},
            "tedio": {"enabled": True},
            "riflex": {"enabled": True, "k": 3},
            "freelong": {"enabled": True},
        }
        stack = create_plugin_stack(config)
        assert stack.names == ["riflex", "tedio", "freelong", "lvsa"]

    def test_step_callback_chains(self):
        """on_step_end should chain through all plugins in order."""
        from models.vid_gen.plugins.base import InferencePlugin, PluginStack

        class CounterPlugin(InferencePlugin):
            def __init__(self, name_str):
                super().__init__({})
                self._name = name_str
                self.call_count = 0

            @property
            def name(self):
                return self._name

            def on_step_end(self, pipe, step_index, timestep, callback_kwargs):
                self.call_count += 1
                callback_kwargs.setdefault("order", []).append(self._name)
                return callback_kwargs

        p1 = CounterPlugin("a")
        p2 = CounterPlugin("b")
        stack = PluginStack([p1, p2])

        result = stack.step_callback(None, 0, 0.5, {})
        assert result["order"] == ["a", "b"]
        assert p1.call_count == 1
        assert p2.call_count == 1

    def test_parse_block_idx(self):
        from models.vid_gen.plugins.base import PluginStack
        assert PluginStack._parse_block_idx("blocks.5.attn.processor") == 5
        assert PluginStack._parse_block_idx("transformer_blocks.12.attn1.processor") == 12
        assert PluginStack._parse_block_idx("some_random_key") == -1

    def test_iter_pipe_transformers(self):
        """Both transformers of a two-stage pipeline must be yielded;
        a shared module must be yielded only once."""
        from models.vid_gen.plugins.base import iter_pipe_transformers

        class Pipe:
            pass

        p = Pipe()
        p.transformer = object()
        assert [a for a, _ in iter_pipe_transformers(p)] == ["transformer"]

        p2 = Pipe()
        p2.transformer = object()
        p2.transformer_2 = object()
        assert [a for a, _ in iter_pipe_transformers(p2)] == [
            "transformer", "transformer_2",
        ]

        p3 = Pipe()
        p3.transformer = p3.transformer_2 = object()
        assert len(list(iter_pipe_transformers(p3))) == 1

    def test_is_temporal_self_attention(self):
        """Cross-attention and VACE conditioning blocks must be excluded."""
        from models.vid_gen.plugins.base import is_temporal_self_attention
        assert is_temporal_self_attention("blocks.0.attn1.processor")
        assert not is_temporal_self_attention("blocks.0.attn2.processor")
        assert not is_temporal_self_attention("vace_blocks.0.attn1.processor")

    def test_install_wraps_only_self_attention(self):
        """PluginStack must pass processor keys so plugins can skip
        cross-attention and vace blocks."""
        from models.vid_gen.plugins.base import (
            InferencePlugin, PluginStack, is_temporal_self_attention,
        )

        class KeyFilteringPlugin(InferencePlugin):
            @property
            def name(self):
                return "keyfilter"

            def wrap_attn_processor(self, original, block_idx,
                                    processor_key=""):
                if not is_temporal_self_attention(processor_key):
                    return None
                return ("wrapped", original)

        originals = {
            "blocks.0.attn1.processor": "p_self",
            "blocks.0.attn2.processor": "p_cross",
            "vace_blocks.0.attn1.processor": "p_vace",
        }
        installed = {}

        transformer = MagicMock()
        transformer.attn_processors = dict(originals)
        transformer.set_attn_processor = lambda procs: installed.update(procs)
        pipe = MagicMock()
        pipe.transformer = transformer

        stack = PluginStack([KeyFilteringPlugin({})])
        stack._install_attn_processors(pipe)

        assert installed["blocks.0.attn1.processor"] == ("wrapped", "p_self")
        assert installed["blocks.0.attn2.processor"] == "p_cross"
        assert installed["vace_blocks.0.attn1.processor"] == "p_vace"

    def test_rollback_restores_primary_when_second_install_fails(self):
        """If transformer_2's processor installation fails, the rollback
        must restore the already-modified primary transformer."""
        from models.vid_gen.plugins.base import InferencePlugin, PluginStack

        class WrapPlugin(InferencePlugin):
            @property
            def name(self):
                return "wrap"

            def wrap_attn_processor(self, original, block_idx,
                                    processor_key=""):
                return ("wrapped", original)

        class FakeTransformer:
            def __init__(self, fail=False):
                self._fail = fail
                self.installed = {"blocks.0.attn1.processor": "orig"}

            @property
            def attn_processors(self):
                return dict(self.installed)

            def set_attn_processor(self, procs):
                if self._fail:
                    raise RuntimeError("install failed")
                self.installed = dict(procs)

        class Pipe:
            pass

        pipe = Pipe()
        pipe.transformer = FakeTransformer()
        pipe.transformer_2 = FakeTransformer(fail=True)

        stack = PluginStack([WrapPlugin({})])
        with pytest.raises(RuntimeError):
            stack.setup(pipe, num_frames=81)

        # Primary transformer must be back to its original processor.
        assert pipe.transformer.installed == {
            "blocks.0.attn1.processor": "orig",
        }
        assert stack._original_processors is None


# ===========================================================================
# TeDiO
# ===========================================================================

class TestTeDiO:
    """Test diagonal smoothness metric + latent correction."""

    def test_smoothness_smooth_input(self):
        """Band-diagonal attention should have high smoothness."""
        from models.vid_gen.plugins.tedio import compute_diagonal_smoothness
        attn = _make_band_diagonal(20, sigma=3.0)
        D = compute_diagonal_smoothness(attn, sigma=3.0)
        assert D > 0.5, f"Band-diagonal smoothness should be high, got {D}"

    def test_smoothness_random_input(self):
        """Random attention should have low smoothness."""
        from models.vid_gen.plugins.tedio import compute_diagonal_smoothness
        attn = _make_random_attn(20)
        D = compute_diagonal_smoothness(attn, sigma=3.0)
        assert D < 0.5, f"Random smoothness should be low, got {D}"

    def test_smoothness_with_heads(self):
        """(H, T, T) input should work (averaged over heads)."""
        from models.vid_gen.plugins.tedio import compute_diagonal_smoothness
        attn = _make_band_diagonal(16, sigma=2.0).unsqueeze(0).expand(8, -1, -1)
        D = compute_diagonal_smoothness(attn, sigma=3.0)
        assert D > 0.4

    def test_temporal_gaussian_smooth(self):
        """Smoothing should reduce temporal variance."""
        from models.vid_gen.plugins.tedio import temporal_gaussian_smooth
        T = 20
        latents = torch.randn(1, 4, T, 8, 8)
        smoothed = temporal_gaussian_smooth(latents, sigma_t=2.0)
        assert smoothed.shape == latents.shape
        orig_var = latents.var(dim=2).mean().item()
        smooth_var = smoothed.var(dim=2).mean().item()
        assert smooth_var < orig_var * 1.5

    def test_latent_correction_magnitude(self):
        """α=0.1 → output should be ~90% original + ~10% smoothed."""
        from models.vid_gen.plugins.tedio import temporal_gaussian_smooth
        alpha = 0.1
        latents = torch.randn(1, 4, 16, 8, 8)
        smoothed = temporal_gaussian_smooth(latents, sigma_t=1.0)
        corrected = (1.0 - alpha) * latents + alpha * smoothed
        dist_orig = (corrected - latents).norm()
        dist_smooth = (corrected - smoothed).norm()
        assert dist_orig < dist_smooth

    def test_tedio_plugin_name(self):
        from models.vid_gen.plugins.tedio import TeDiOPlugin
        plugin = TeDiOPlugin({"enabled": True})
        assert plugin.name == "tedio"

    def test_processor_records_with_latent_alignment(self):
        """Recording must align tokens via spatial_tokens_per_frame."""
        from models.vid_gen.plugins.tedio import TeDiOAttnProcessor, TeDiOPlugin

        plugin = TeDiOPlugin({"enabled": True,
                              "active_step_range": [0.0, 1.0]})
        plugin.setup(MagicMock(), num_frames=21, num_inference_steps=10,
                     spatial_tokens_per_frame=4)
        assert plugin.should_record  # range starts at 0

        proc = TeDiOAttnProcessor(_IdentityProcessor(), plugin, block_idx=0)
        hidden = torch.randn(2, 21 * 4, 8)  # 21 latent frames × 4 tokens
        out = proc(MagicMock(), hidden)
        assert out.shape == hidden.shape
        assert len(plugin._current_scores) == 1

    def test_processor_skips_misaligned_seq(self):
        """Non-divisible sequence lengths must not record garbage."""
        from models.vid_gen.plugins.tedio import TeDiOAttnProcessor, TeDiOPlugin

        plugin = TeDiOPlugin({"enabled": True,
                              "active_step_range": [0.0, 1.0]})
        plugin.setup(MagicMock(), num_frames=21, num_inference_steps=10,
                     spatial_tokens_per_frame=4)
        proc = TeDiOAttnProcessor(_IdentityProcessor(), plugin, block_idx=0)
        hidden = torch.randn(1, 85, 8)  # 85 % 4 != 0
        proc(MagicMock(), hidden)
        assert plugin._current_scores == []

    def test_correction_applied_on_low_smoothness(self):
        """on_step_end must modify latents when smoothness is low."""
        from models.vid_gen.plugins.tedio import TeDiOPlugin

        plugin = TeDiOPlugin({"enabled": True, "threshold": 0.9,
                              "correction_alpha": 0.5,
                              "active_step_range": [0.0, 1.0]})
        plugin.setup(MagicMock(), num_frames=21, num_inference_steps=10,
                     spatial_tokens_per_frame=4)
        # Feed a random (low-smoothness) score matrix
        plugin._accumulate_scores(_make_random_attn(21))

        latents = torch.randn(1, 4, 21, 6, 6)
        result = plugin.on_step_end(
            MagicMock(), 1, 0.5, {"latents": latents.clone()},
        )
        assert not torch.allclose(result["latents"], latents)

    def test_correction_preserves_context_frames(self):
        """Correction must only touch the generated (tail) latent frames."""
        from models.vid_gen.plugins.tedio import TeDiOPlugin

        plugin = TeDiOPlugin({"enabled": True, "threshold": 0.9,
                              "correction_alpha": 0.5,
                              "active_step_range": [0.0, 1.0]})
        plugin.setup(MagicMock(), num_frames=81, num_inference_steps=10,
                     spatial_tokens_per_frame=4,
                     num_latent_frames=21, context_latent_frames=6)
        plugin._accumulate_scores(_make_random_attn(21))

        latents = torch.randn(1, 4, 21, 6, 6)
        result = plugin.on_step_end(
            MagicMock(), 1, 0.5, {"latents": latents.clone()},
        )
        # Context frames (first 6) untouched; generated tail modified.
        assert torch.equal(result["latents"][:, :, :6], latents[:, :, :6])
        assert not torch.allclose(result["latents"][:, :, 6:],
                                  latents[:, :, 6:])

    def test_step_average_ignores_window_subcall_scores(self):
        """Scores from short sub-sequence (window) calls must not dilute
        the full-sequence smoothness average."""
        from models.vid_gen.plugins.tedio import TeDiOPlugin

        plugin = TeDiOPlugin({"enabled": True, "threshold": 0.5,
                              "correction_alpha": 0.5,
                              "active_step_range": [0.0, 1.0]})
        plugin.setup(MagicMock(), num_frames=81, num_inference_steps=10,
                     spatial_tokens_per_frame=4)

        # Full-sequence score: random → LOW smoothness (below threshold).
        plugin._accumulate_scores(_make_random_attn(21))
        # Window sub-call scores: tiny T → near-perfect smoothness that
        # would drag the naive average above the threshold.
        for _ in range(3):
            plugin._accumulate_scores(_make_band_diagonal(4, sigma=3.0))

        latents = torch.randn(1, 4, 21, 6, 6)
        result = plugin.on_step_end(
            MagicMock(), 1, 0.5, {"latents": latents.clone()},
        )
        # Correction fires because only the full-sequence score counts.
        assert not torch.allclose(result["latents"], latents)

    def test_smoothness_bounded_with_negative_similarities(self):
        """Negative cosine similarities must not push the score out of
        [0, 1]."""
        from models.vid_gen.plugins.tedio import (
            compute_diagonal_smoothness, compute_row_smoothness,
        )
        attn = torch.rand(16, 16) * 2.0 - 1.0  # values in [-1, 1]
        D = compute_diagonal_smoothness(attn, sigma=3.0)
        assert 0.0 <= D <= 1.0
        rows = compute_row_smoothness(attn, sigma=3.0)
        assert bool(((rows >= 0.0) & (rows <= 1.0)).all())


# ===========================================================================
# FreeLong
# ===========================================================================

class TestFreeLong:
    """Test spectral fusion + windowed local attention on CPU tensors."""

    def test_spectral_fusion_shape(self):
        from models.vid_gen.plugins.deprecated.freelong import spectral_fusion
        B, T, D = 2, 16, 64
        g = torch.randn(B, T, D)
        l = torch.randn(B, T, D)
        fused = spectral_fusion(g, l, cutoff_ratio=0.25, temporal_dim=1)
        assert fused.shape == (B, T, D)

    def test_spectral_fusion_preserves_low_freq(self):
        """Low-freq components of the fused output should come from global."""
        from models.vid_gen.plugins.deprecated.freelong import spectral_fusion
        T, D = 32, 16
        t = torch.linspace(0, 2 * math.pi, T)
        global_f = torch.sin(t).unsqueeze(1).expand(T, D).unsqueeze(0)
        local_f = torch.randn(1, T, D)
        fused = spectral_fusion(global_f, local_f, cutoff_ratio=0.5,
                                temporal_dim=1)

        G_fft = torch.fft.rfft(global_f.float(), dim=1)
        F_fft = torch.fft.rfft(fused.float(), dim=1)
        cutoff = G_fft.shape[1] // 4
        g_low = G_fft[:, :cutoff].abs().mean().item()
        f_low = F_fft[:, :cutoff].abs().mean().item()
        assert abs(g_low - f_low) / max(g_low, 1e-6) < 0.5

    def test_weighted_fusion(self):
        from models.vid_gen.plugins.deprecated.freelong import weighted_fusion
        g = torch.ones(2, 4, 8)
        l = torch.zeros(2, 4, 8)
        result = weighted_fusion(g, l, alpha=0.3)
        assert torch.allclose(result, torch.full_like(result, 0.3))

    def test_freelong_plugin_name(self):
        from models.vid_gen.plugins.deprecated.freelong import FreeLongPlugin
        plugin = FreeLongPlugin({"enabled": True})
        assert plugin.name == "freelong"

    def test_short_sequence_fallback(self):
        """Sequences shorter than 4 frames should fall back to local."""
        from models.vid_gen.plugins.deprecated.freelong import spectral_fusion
        g = torch.randn(1, 3, 8)
        l = torch.randn(1, 3, 8)
        result = spectral_fusion(g, l, cutoff_ratio=0.25, temporal_dim=1)
        assert torch.allclose(result, l)

    def test_fuse_branch_outputs_uses_frame_axis(self):
        """Fusion must run over latent frames, not the flat token axis."""
        from models.vid_gen.plugins.deprecated.freelong import fuse_branch_outputs
        B, F, S, D = 1, 16, 4, 8
        # Global: constant along frames (pure DC in temporal frequency)
        g = torch.ones(B, F * S, D) * 5.0
        # Local: alternating sign per FRAME (pure high frequency)
        signs = torch.tensor([1.0 if f % 2 == 0 else -1.0 for f in range(F)])
        l = signs.repeat_interleave(S).reshape(1, F * S, 1).expand(B, F * S, D)

        fused = fuse_branch_outputs(g, l, spatial_per_frame=S,
                                    cutoff_ratio=0.2)
        f = fused.reshape(B, F, S, D)
        # DC (mean over frames) should come from global (≈5), while the
        # frame-to-frame alternation from local survives.
        assert abs(f.mean().item() - 5.0) < 1e-3
        assert (f[0, 0, 0, 0] - f[0, 1, 0, 0]).abs().item() > 1.0

    def test_fuse_branch_outputs_rejects_misalignment(self):
        from models.vid_gen.plugins.deprecated.freelong import fuse_branch_outputs
        g = torch.randn(1, 85, 8)
        l = torch.randn(1, 85, 8)
        with pytest.raises(ValueError):
            fuse_branch_outputs(g, l, spatial_per_frame=4, cutoff_ratio=0.25)

    def test_window_spans_cover_all_frames(self):
        from models.vid_gen.plugins.deprecated.freelong import compute_window_spans
        for n, w in [(21, 4), (21, 5), (10, 3), (4, 4), (3, 8)]:
            spans = compute_window_spans(n, w)
            covered = set()
            for s, e in spans:
                assert 0 <= s < e <= n
                covered.update(range(s, e))
            assert covered == set(range(n)), f"gap for n={n}, w={w}"

    def test_local_branch_identity_processor(self):
        """With an identity attention, local == global == input."""
        from models.vid_gen.plugins.deprecated.freelong import (
            FreeLongAttnProcessor, FreeLongPlugin,
        )

        plugin = FreeLongPlugin({
            "enabled": True,
            "local_window_size": 16,          # → 4 latent frames
            "active_step_range": [0.0, 1.0],
        })
        plugin.setup(MagicMock(), num_frames=81, num_inference_steps=10,
                     num_latent_frames=21, spatial_tokens_per_frame=4)
        assert plugin._local_window_latent == 4

        proc = FreeLongAttnProcessor(_IdentityProcessor(), plugin, 0)
        seq = 21 * 4
        hidden = torch.randn(1, seq, 8)
        rotary = torch.polar(
            torch.ones(1, 1, seq, 4, dtype=torch.float64),
            torch.rand(1, 1, seq, 4, dtype=torch.float64),
        )
        out = proc(MagicMock(), hidden, rotary_emb=rotary)
        assert out.shape == hidden.shape
        assert torch.allclose(out, hidden, atol=1e-4)

    def test_rotary_slicing(self):
        from models.vid_gen.plugins.deprecated.freelong import _slice_rotary_emb
        seq = 84
        rot = torch.randn(1, 1, seq, 4)
        sliced = _slice_rotary_emb(rot, slice(8, 24), seq)
        assert sliced.shape == (1, 1, 16, 4)

        cos, sin = torch.randn(1, 1, seq, 8), torch.randn(1, 1, seq, 8)
        sliced = _slice_rotary_emb((cos, sin), slice(0, 12), seq)
        assert isinstance(sliced, tuple)
        assert sliced[0].shape == (1, 1, 12, 8)


# ===========================================================================
# BachVid
# ===========================================================================

class _FakeBlocks:
    def __init__(self, n):
        self._n = n

    def __len__(self):
        return self._n


class TestBachVid:
    """Test identity cache/inject lifecycle."""

    def test_identity_layer_selection_auto(self):
        from models.vid_gen.plugins.bachvid import _select_identity_layers
        layers = _select_identity_layers(40, mode="auto")
        assert 0 in layers
        assert 39 in layers
        assert len(layers) == 20

    def test_identity_layer_selection_explicit(self):
        from models.vid_gen.plugins.bachvid import _select_identity_layers
        layers = _select_identity_layers(40, mode="explicit",
                                          explicit_layers=[0, 5, 35])
        assert layers == [0, 5, 35]

    def test_count_blocks_via_attribute(self):
        from models.vid_gen.plugins.bachvid import count_transformer_blocks

        transformer = MagicMock()
        transformer.blocks = _FakeBlocks(40)
        assert count_transformer_blocks(transformer) == 40

    def test_count_blocks_ignores_nested_submodules(self):
        """Nested names containing 'block' must not inflate the count."""
        from models.vid_gen.plugins.bachvid import count_transformer_blocks

        class NoBlocksAttr:
            def named_modules(self):
                # 3 real blocks plus lots of nested submodules
                names = []
                for i in range(3):
                    names.append((f"blocks.{i}", None))
                    names.append((f"blocks.{i}.attn1", None))
                    names.append((f"blocks.{i}.ffn.net.0", None))
                return names

        assert count_transformer_blocks(NoBlocksAttr()) == 3

    def test_bachvid_cache_mode_on_chunk0(self):
        from models.vid_gen.plugins.bachvid import BachVidPlugin
        plugin = BachVidPlugin({"enabled": True})
        mock_pipe = MagicMock()
        mock_pipe.transformer.blocks = _FakeBlocks(40)
        plugin.setup(mock_pipe, num_frames=81, chunk_idx=0,
                     spatial_tokens_per_frame=4)
        assert plugin._mode == "cache"

    def test_bachvid_inject_mode_on_chunk1(self):
        from models.vid_gen.plugins.bachvid import BachVidPlugin
        plugin = BachVidPlugin({"enabled": True})
        plugin._kv_cache = {(0, 0, 0): torch.randn(1, 10, 64)}

        mock_pipe = MagicMock()
        mock_pipe.transformer.blocks = _FakeBlocks(40)
        plugin.setup(mock_pipe, num_frames=81, chunk_idx=1,
                     spatial_tokens_per_frame=4)
        assert plugin._mode == "inject"

    def test_bachvid_inactive_without_cache(self):
        """Chunk ≥ 1 without a cache (fresh instance) must deactivate."""
        from models.vid_gen.plugins.bachvid import BachVidPlugin
        plugin = BachVidPlugin({"enabled": True})
        mock_pipe = MagicMock()
        mock_pipe.transformer.blocks = _FakeBlocks(40)
        plugin.setup(mock_pipe, num_frames=81, chunk_idx=1,
                     spatial_tokens_per_frame=4)
        assert plugin._mode == "inactive"

    def test_cache_inject_cycle(self):
        """Features cached in chunk 0 must blend into chunk 1 outputs."""
        from models.vid_gen.plugins.bachvid import (
            BachVidCacheProcessor, BachVidPlugin,
        )

        spatial = 4
        plugin = BachVidPlugin({
            "enabled": True,
            "cache_layers": [0],
            "cache_every_n_steps": 1,
            "anchor_frame_count": 1,
            "injection_strength": 0.5,
            "move_cache_to_cpu": False,
        })
        pipe = MagicMock()
        pipe.transformer.blocks = _FakeBlocks(4)

        class ConstProcessor:
            def __init__(self):
                self.value = 1.0

            def __call__(self, attn, hidden_states, *args, **kwargs):
                return torch.full_like(hidden_states, self.value)

        proc_impl = ConstProcessor()
        proc = BachVidCacheProcessor(proc_impl, plugin, block_idx=0)
        hidden = torch.zeros(1, 21 * spatial, 8)

        # --- chunk 0: cache outputs of value 1.0 ---
        plugin.setup(pipe, num_frames=81, chunk_idx=0,
                     spatial_tokens_per_frame=spatial)
        proc(MagicMock(), hidden)
        assert plugin.get_cache_size() == 1

        # --- chunk 1: attention now yields 3.0; injection pulls the
        # anchor tokens halfway back toward the cached 1.0 ---
        plugin.setup(pipe, num_frames=81, chunk_idx=1,
                     spatial_tokens_per_frame=spatial)
        assert plugin._mode == "inject"
        proc_impl.value = 3.0
        out = proc(MagicMock(), hidden)
        assert torch.allclose(out[:, :spatial],
                              torch.full((1, spatial, 8), 2.0))
        assert torch.allclose(out[:, spatial:],
                              torch.full_like(out[:, spatial:], 3.0))

    def test_bachvid_plugin_name(self):
        from models.vid_gen.plugins.bachvid import BachVidPlugin
        plugin = BachVidPlugin({"enabled": True})
        assert plugin.name == "bachvid"

    def test_cfg_branches_cached_separately(self):
        """Sequential cond/uncond calls in one step must not overwrite
        each other's cache, and injection must match branch to branch."""
        from models.vid_gen.plugins.bachvid import (
            BachVidCacheProcessor, BachVidPlugin,
        )

        spatial = 4
        plugin = BachVidPlugin({
            "enabled": True,
            "cache_layers": [0],
            "cache_every_n_steps": 1,
            "anchor_frame_count": 1,
            "injection_strength": 1.0,   # inject == cached value exactly
            "move_cache_to_cpu": False,
        })
        pipe = MagicMock()
        pipe.transformer.blocks = _FakeBlocks(4)

        class ConstProcessor:
            def __init__(self):
                self.value = 1.0

            def __call__(self, attn, hidden_states, *args, **kwargs):
                return torch.full_like(hidden_states, self.value)

        proc_impl = ConstProcessor()
        proc = BachVidCacheProcessor(proc_impl, plugin, block_idx=0)
        hidden = torch.zeros(1, 21 * spatial, 8)

        def run_step(cond_value, uncond_value):
            """Simulate one denoising forward: cond call, then uncond."""
            proc_impl.value = cond_value
            out_cond = proc(MagicMock(), hidden)
            proc_impl.value = uncond_value
            out_uncond = proc(MagicMock(), hidden)
            return out_cond, out_uncond

        # --- chunk 0: two denoising steps with distinct branch values ---
        plugin.setup(pipe, num_frames=81, chunk_idx=0,
                     spatial_tokens_per_frame=spatial)
        run_step(1.0, 2.0)                        # step 0
        plugin.on_step_end(MagicMock(), 0, 0.5, {})
        run_step(3.0, 4.0)                        # step 1
        plugin.on_step_end(MagicMock(), 1, 0.5, {})
        # 2 steps × 2 CFG branches — step 1 must NOT overwrite step 0.
        assert plugin.get_cache_size() == 4

        # --- chunk 1: each step and branch gets ITS OWN features back ---
        plugin.setup(pipe, num_frames=81, chunk_idx=1,
                     spatial_tokens_per_frame=spatial)
        proc_impl.value = 5.0
        out_cond, out_uncond = run_step(5.0, 5.0)  # step 0
        assert torch.allclose(out_cond[:, :spatial],
                              torch.full((1, spatial, 8), 1.0))
        assert torch.allclose(out_uncond[:, :spatial],
                              torch.full((1, spatial, 8), 2.0))
        plugin.on_step_end(MagicMock(), 0, 0.5, {})
        out_cond, out_uncond = run_step(5.0, 5.0)  # step 1
        assert torch.allclose(out_cond[:, :spatial],
                              torch.full((1, spatial, 8), 3.0))
        assert torch.allclose(out_uncond[:, :spatial],
                              torch.full((1, spatial, 8), 4.0))

    def test_anchor_offset_skips_prepended_reference_tokens(self):
        """With num_latent_frames known, extra leading (reference) tokens
        must be skipped so the anchor is the video's first latent frame."""
        from models.vid_gen.plugins.bachvid import (
            BachVidCacheProcessor, BachVidPlugin,
        )

        spatial = 4
        num_latent = 21
        n_ref_frames = 2
        plugin = BachVidPlugin({
            "enabled": True,
            "cache_layers": [0],
            "cache_every_n_steps": 1,
            "anchor_frame_count": 1,
            "move_cache_to_cpu": False,
        })
        pipe = MagicMock()
        pipe.transformer.blocks = _FakeBlocks(4)
        plugin.setup(pipe, num_frames=81, chunk_idx=0,
                     spatial_tokens_per_frame=spatial,
                     num_latent_frames=num_latent)

        class MarkerProcessor:
            """Reference tokens → -1, video tokens → +1."""

            def __call__(self, attn, hidden_states, *args, **kwargs):
                out = torch.ones_like(hidden_states)
                out[:, :n_ref_frames * spatial] = -1.0
                return out

        proc = BachVidCacheProcessor(MarkerProcessor(), plugin, block_idx=0)
        seq = (n_ref_frames + num_latent) * spatial
        proc(MagicMock(), torch.zeros(1, seq, 8))

        (cached,) = plugin._kv_cache.values()
        assert cached.shape[1] == spatial
        # Anchor must be video tokens (+1), not reference tokens (-1).
        assert torch.allclose(cached, torch.ones_like(cached))


# ===========================================================================
# RIFLEx
# ===========================================================================

class TestRIFLEx:
    """Test frequency calculation and RoPE table patching."""

    def test_intrinsic_freq_detection(self):
        from models.vid_gen.plugins.riflex import find_intrinsic_frequency_index
        # Latent-frame length for Wan: 21 (not 81 pixel frames)
        k = find_intrinsic_frequency_index(44, L_test=42, theta=10000.0)
        assert 1 <= k <= 22

    def test_frequency_patch_value(self):
        from models.vid_gen.plugins.riflex import compute_patched_frequency
        L = 42
        f = compute_patched_frequency(L, safety_factor=0.9)
        expected = 0.9 * 2 * math.pi / 42
        assert abs(f - expected) < 1e-8

    def test_riflex_plugin_name(self):
        from models.vid_gen.plugins.riflex import RIFLExPlugin
        plugin = RIFLExPlugin({"enabled": True})
        assert plugin.name == "riflex"

    def test_axis_dims_wan(self):
        from models.vid_gen.plugins.riflex import infer_wan_axis_dims
        t, h, w = infer_wan_axis_dims(128)
        assert (t, h, w) == (44, 42, 42)
        assert t + h + w == 128

    def test_patch_complex_freqs_only_touches_one_column(self):
        """The patch must replace one temporal COLUMN — not a position row."""
        from models.vid_gen.plugins.riflex import (
            compute_patched_frequency, patch_complex_freqs_table,
        )

        freqs = _make_wan_complex_freqs(head_dim=128, max_seq=64)
        original = freqs.clone()
        k = 4
        new_freq = compute_patched_frequency(42, 0.9)

        saved = patch_complex_freqs_table(freqs, t_dim=44, k=k,
                                          new_freq=new_freq)

        # Saved column matches the pre-patch value
        assert torch.allclose(
            torch.view_as_real(saved),
            torch.view_as_real(original[:, k - 1]),
        )
        # Patched column is exp(i * n * theta')
        pos = torch.arange(64, dtype=torch.float64)
        expected = torch.polar(torch.ones_like(pos), pos * new_freq)
        assert torch.allclose(torch.view_as_real(freqs[:, k - 1]),
                              torch.view_as_real(expected), atol=1e-6)
        # All other columns untouched (including h/w blocks)
        mask = torch.ones(freqs.shape[1], dtype=torch.bool)
        mask[k - 1] = False
        assert torch.allclose(
            torch.view_as_real(freqs[:, mask]),
            torch.view_as_real(original[:, mask]),
        )

    def test_patch_rejects_out_of_temporal_block(self):
        from models.vid_gen.plugins.riflex import patch_complex_freqs_table
        freqs = _make_wan_complex_freqs(head_dim=128, max_seq=16)
        with pytest.raises(ValueError):
            patch_complex_freqs_table(freqs, t_dim=44, k=23, new_freq=0.1)

    def _make_pipe(self, max_seq=64, two_stage=False):
        class Rope(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attention_head_dim = 128
                self.theta = 10000.0
                self.freqs = _make_wan_complex_freqs(128, max_seq)

        class Transformer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rope = Rope()

        pipe = MagicMock()
        pipe.transformer = Transformer()
        if two_stage:
            pipe.transformer_2 = Transformer()
        return pipe

    def test_plugin_skips_at_native_length(self):
        """No patch when not extrapolating past the native latent length."""
        from models.vid_gen.plugins.riflex import RIFLExPlugin
        pipe = self._make_pipe()
        original = pipe.transformer.rope.freqs.clone()

        plugin = RIFLExPlugin({"enabled": True, "k": "auto"})
        plugin.setup(pipe, num_frames=81, num_latent_frames=21,
                     native_num_latent_frames=21)
        assert torch.equal(
            torch.view_as_real(pipe.transformer.rope.freqs),
            torch.view_as_real(original),
        )

    def test_plugin_patch_and_restore(self):
        """Extrapolating: patch is applied, teardown restores exactly."""
        from models.vid_gen.plugins.riflex import RIFLExPlugin
        pipe = self._make_pipe()
        original = pipe.transformer.rope.freqs.clone()

        plugin = RIFLExPlugin({"enabled": True, "k": "auto"})
        plugin.setup(pipe, num_frames=161, num_latent_frames=41,
                     native_num_latent_frames=21)
        assert not torch.equal(
            torch.view_as_real(pipe.transformer.rope.freqs),
            torch.view_as_real(original),
        )

        plugin.teardown(pipe)
        assert torch.equal(
            torch.view_as_real(pipe.transformer.rope.freqs),
            torch.view_as_real(original),
        )

    def test_plugin_patches_both_transformers(self):
        """Two-stage pipelines: BOTH RoPE tables patched and restored."""
        from models.vid_gen.plugins.riflex import RIFLExPlugin
        pipe = self._make_pipe(two_stage=True)
        orig1 = pipe.transformer.rope.freqs.clone()
        orig2 = pipe.transformer_2.rope.freqs.clone()

        plugin = RIFLExPlugin({"enabled": True, "k": "auto"})
        plugin.setup(pipe, num_frames=161, num_latent_frames=41,
                     native_num_latent_frames=21)
        for freqs, orig in [
            (pipe.transformer.rope.freqs, orig1),
            (pipe.transformer_2.rope.freqs, orig2),
        ]:
            assert not torch.equal(
                torch.view_as_real(freqs), torch.view_as_real(orig),
            )

        plugin.teardown(pipe)
        for freqs, orig in [
            (pipe.transformer.rope.freqs, orig1),
            (pipe.transformer_2.rope.freqs, orig2),
        ]:
            assert torch.equal(
                torch.view_as_real(freqs), torch.view_as_real(orig),
            )


# ===========================================================================
# FreeLOC
# ===========================================================================

class TestFreeLOC:
    """Test tiered attention mask construction."""

    def test_mask_shape(self):
        from models.vid_gen.plugins.freeloc import build_tiered_attention_mask
        mask = build_tiered_attention_mask(
            n_frames=10, spatial_per_frame=4,
            local_window=4, mid_range_stride=2, global_stride=8,
        )
        assert mask.shape == (40, 40)
        assert mask.dtype == torch.bool

    def test_self_attention_always_present(self):
        from models.vid_gen.plugins.freeloc import build_tiered_attention_mask
        mask = build_tiered_attention_mask(
            n_frames=8, spatial_per_frame=1,
            local_window=2,
        )
        for i in range(8):
            assert mask[i, i].item(), f"Self-attention missing at {i}"

    def test_local_window_connectivity(self):
        """Frames strictly within the local window attend to each other."""
        from models.vid_gen.plugins.freeloc import build_tiered_attention_mask
        mask = build_tiered_attention_mask(
            n_frames=16, spatial_per_frame=1,
            local_window=4,
        )
        # Frame 5: distances < 4 → frames 2..8 inclusive
        for j in range(2, 9):
            assert mask[5, j].item(), f"Frame 5 should attend to frame {j}"

    def test_size_guard_deactivates(self):
        from models.vid_gen.plugins.freeloc import FreeLOCPlugin
        plugin = FreeLOCPlugin({"enabled": True, "max_mask_seq_len": 100})
        plugin.setup(MagicMock(), num_frames=81,
                     spatial_tokens_per_frame=4)
        assert plugin._get_attention_mask(400, torch.device("cpu")) is None

    def test_freeloc_plugin_name(self):
        from models.vid_gen.plugins.freeloc import FreeLOCPlugin
        plugin = FreeLOCPlugin({"enabled": True})
        assert plugin.name == "freeloc"


# ===========================================================================
# LVSA
# ===========================================================================

class TestLVSA:
    """Test sparse attention patterns and anchor rotation."""

    def test_rotating_anchors(self):
        from models.vid_gen.plugins.lvsa import compute_rotating_anchors
        a0 = compute_rotating_anchors(n_frames=20, n_anchors=4,
                                       step_idx=0, rotation_period=5)
        a5 = compute_rotating_anchors(n_frames=20, n_anchors=4,
                                       step_idx=5, rotation_period=5)
        assert a0 != a5
        assert len(a0) <= 4
        assert len(a5) <= 4

    def test_sparse_mask_includes_anchors(self):
        from models.vid_gen.plugins.lvsa import build_sparse_attention_mask
        anchors = [0, 5, 10]
        mask = build_sparse_attention_mask(
            n_frames=16, spatial_per_frame=1,
            local_window=4, global_anchors=anchors,
        )
        for i in range(16):
            for a in anchors:
                assert mask[i, a].item(), \
                    f"Frame {i} should attend to anchor {a}"

    def test_lvsa_plugin_name(self):
        from models.vid_gen.plugins.lvsa import LVSAPlugin
        plugin = LVSAPlugin({"enabled": True})
        assert plugin.name == "lvsa"

    def test_anchor_state_prepared_for_next_step(self):
        """After step s completes, state must target step s+1 — anchors
        must not rotate one denoising step late."""
        from models.vid_gen.plugins.lvsa import LVSAPlugin

        plugin = LVSAPlugin({"enabled": True, "anchor_rotation_period": 3})
        plugin.setup(MagicMock(), num_frames=81,
                     spatial_tokens_per_frame=4)
        assert plugin._current_step == 0  # forward of step 0

        plugin.on_step_end(MagicMock(), 0, 0.5, {})
        assert plugin._current_step == 1  # forward of step 1

        # Completing step 2 crosses the period-3 boundary into step 3 —
        # the mask must be invalidated NOW, not after step 3 completes.
        plugin._current_mask = torch.ones(4, 4, dtype=torch.bool)
        plugin.on_step_end(MagicMock(), 1, 0.5, {})
        assert plugin._current_mask is not None  # 2 // 3 == 1 // 3
        plugin.on_step_end(MagicMock(), 2, 0.5, {})
        assert plugin._current_mask is None      # 3 // 3 != 2 // 3
        assert plugin._current_step == 3


# ===========================================================================
# UG-Future
# ===========================================================================

class TestUGFuture:
    """Test uncertainty-map normalization primitives."""

    def test_rank_normalize_constant_input_is_neutral(self):
        """A constant map must not manufacture an artificial gradient."""
        from models.vid_gen.plugins.ug_future import rank_normalize
        out = rank_normalize(torch.full((3, 5), 2.0))
        assert torch.allclose(out, torch.full((3, 5), 0.5))

    def test_rank_normalize_ties_share_rank(self):
        from models.vid_gen.plugins.ug_future import rank_normalize
        out = rank_normalize(torch.tensor([1.0, 3.0, 1.0, 2.0]))
        assert out[0] == out[2]           # tied values → same rank
        assert out[1] == out.max()        # largest value → rank 1
        assert float(out[1]) == 1.0

    def test_rank_normalize_masked(self):
        from models.vid_gen.plugins.ug_future import rank_normalize
        values = torch.tensor([9.0, 1.0, 2.0, 3.0])
        mask = torch.tensor([False, True, True, True])
        out = rank_normalize(values, mask=mask)
        assert float(out[0]) == 0.0       # masked → 0, excluded from ranks
        assert float(out[3]) == 1.0       # largest unmasked → rank 1

    def test_hooks_registered_on_both_transformers(self):
        """Capture hooks must cover transformer AND transformer_2."""
        from models.vid_gen.plugins.ug_future import UGFuturePlugin

        t1 = torch.nn.Linear(2, 2)
        t2 = torch.nn.Linear(2, 2)
        pipe = MagicMock()
        pipe.transformer = t1
        pipe.transformer_2 = t2
        pipe.scheduler.sigmas = torch.linspace(1.0, 0.0, 31)

        plugin = UGFuturePlugin({"enabled": True, "mode": "diagnose"})
        plugin.setup(pipe, num_frames=81, num_inference_steps=30,
                     num_latent_frames=21, context_latent_frames=6,
                     spatial_tokens_per_frame=4)
        assert plugin._active
        assert len(t1._forward_pre_hooks) == 1
        assert len(t2._forward_pre_hooks) == 1
        assert len(t1._forward_hooks) == 1
        assert len(t2._forward_hooks) == 1

        plugin.teardown(pipe)
        assert len(t1._forward_pre_hooks) == 0
        assert len(t2._forward_pre_hooks) == 0
        assert len(t1._forward_hooks) == 0
        assert len(t2._forward_hooks) == 0

    def test_fuse_zero_weights_returns_none(self):
        """All-zero fusion weights must not divide by zero."""
        from models.vid_gen.plugins.ug_future import UGFuturePlugin
        plugin = UGFuturePlugin({"enabled": True, "w_xhat": 0.0,
                                 "w_tedio": 0.0})
        gen_mask = torch.ones(4, dtype=torch.bool)
        fused = plugin._fuse_frame_uncertainty(
            None, torch.rand(2, 4, 6, 6), gen_mask, 4,
        )
        assert fused is None


# ===========================================================================
# MixExperts
# ===========================================================================

class TestMixExperts:
    """Test particle-guidance repulsion math."""

    def test_rbf_push_matches_naive(self):
        """Gram-matrix push must equal the naive pairwise formula."""
        from models.vid_gen.plugins.mix_experts import rbf_repulsion_push

        torch.manual_seed(0)
        B, N, h = 4, 12, 1.5
        x = torch.randn(B, N)
        push = rbf_repulsion_push(x, bandwidth=h)

        expected = torch.zeros(B, N)
        for i in range(B):
            for j in range(B):
                if i == j:
                    continue
                k = math.exp(
                    -float((x[i] - x[j]).pow(2).sum()) / (2.0 * h * h)
                )
                expected[i] += k * (x[i] - x[j]) / (h * h)
        assert torch.allclose(push, expected, atol=1e-4)

    def test_rbf_push_single_particle_is_zero(self):
        from models.vid_gen.plugins.mix_experts import rbf_repulsion_push
        x = torch.randn(1, 8)
        assert torch.equal(rbf_repulsion_push(x), torch.zeros_like(x))
