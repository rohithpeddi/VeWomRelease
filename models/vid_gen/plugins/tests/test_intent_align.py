"""
CPU unit tests for the IntentAlign plugin.

Validates the pure math (token-span mapping, event-window derivation,
salience/ordering losses) and the plugin's gating/guard logic with
mocked pipeline internals — no GPU required.

Run:
    pytest models/vid_gen/plugins/tests/test_intent_align.py -v
"""

import pytest

torch = pytest.importorskip("torch")

from models.vid_gen.plugins.intent_align import (  # noqa: E402
    IntentAlignPlugin,
    build_token_groups,
    derive_event_windows,
    extract_auto_keywords,
    find_subsequence,
    ordering_loss,
    salience_loss,
    window_to_frames,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_word_tokenizer():
    """Deterministic word-level tokenize_fn sharing one vocabulary."""
    import re
    vocab = {}

    def tokenize(text):
        ids = []
        for w in re.findall(r"[A-Za-z]+", text.lower()):
            ids.append(vocab.setdefault(w, len(vocab) + 10))
        return ids

    return tokenize


class _FakeTokenizerResult:
    def __init__(self, ids):
        self.input_ids = ids


class _FakeTokenizer:
    def __init__(self):
        self._tok = _make_word_tokenizer()

    def __call__(self, text, add_special_tokens=True):
        return _FakeTokenizerResult(self._tok(text))


class _FakeTransformer(torch.nn.Module):
    def __init__(self, n_blocks=4):
        super().__init__()
        self.blocks = torch.nn.ModuleList(
            [torch.nn.Identity() for _ in range(n_blocks)]
        )


class _FakePipe:
    def __init__(self, n_blocks=4):
        self.tokenizer = _FakeTokenizer()
        self.transformer = _FakeTransformer(n_blocks)


# ===========================================================================
# Pure helpers
# ===========================================================================

class TestSubsequenceAndKeywords:

    def test_find_subsequence(self):
        assert find_subsequence([1, 2, 3, 4], [2, 3]) == 1
        assert find_subsequence([1, 2, 3], [3, 4]) == -1
        assert find_subsequence([1, 2], []) == -1
        assert find_subsequence([1], [1, 2]) == -1
        assert find_subsequence([5, 5, 5], [5]) == 0

    def test_auto_keywords_filters_stopwords_and_dedups(self):
        words = extract_auto_keywords(
            "The person pours water into the glass and pours again",
        )
        assert "pours" in words
        assert "water" in words
        assert "glass" in words
        assert "the" not in words
        assert words.count("pours") == 1

    def test_auto_keywords_cap(self):
        prompt = " ".join(f"uniqueword{i}" for i in range(20))
        assert len(extract_auto_keywords(prompt, max_terms=5)) == 5


class TestBuildTokenGroups:

    def test_phrase_subsequence_match(self):
        tok = _make_word_tokenizer()
        prompt = "a person lifts the cup then pours the water"
        groups, n_tokens = build_token_groups(
            tok, prompt,
            [{"phrase": "pours the water", "start": 0.5, "end": 1.0}],
        )
        assert n_tokens == len(tok(prompt))
        assert len(groups) == 1
        ids = tok(prompt)
        phrase_ids = tok("pours the water")
        pos = find_subsequence(ids, phrase_ids)
        assert groups[0].token_indices == list(
            range(pos, pos + len(phrase_ids))
        )
        assert groups[0].window == (0.5, 1.0)

    def test_word_fallback_on_paraphrase(self):
        tok = _make_word_tokenizer()
        prompt = "a person lifts the cup then pours the water"
        # Phrase not a contiguous subsequence — content words still match.
        groups, _ = build_token_groups(
            tok, prompt, [{"phrase": "water pours down"}],
        )
        assert len(groups) == 1
        matched = groups[0].token_indices
        ids = tok(prompt)
        assert ids.index(tok("pours")[0]) in matched
        assert ids.index(tok("water")[0]) in matched
        assert groups[0].window is None

    def test_unmatched_event_dropped(self):
        tok = _make_word_tokenizer()
        groups, _ = build_token_groups(
            tok, "a person stirs the soup",
            [{"phrase": "helicopter explosion"}],
        )
        assert groups == []

    def test_invalid_window_becomes_none(self):
        tok = _make_word_tokenizer()
        groups, _ = build_token_groups(
            tok, "a person stirs the soup",
            [{"phrase": "stirs the soup", "start": 0.9, "end": 0.2}],
        )
        assert len(groups) == 1
        assert groups[0].window is None

    def test_auto_fallback_without_events(self):
        tok = _make_word_tokenizer()
        groups, _ = build_token_groups(
            tok, "the chef slices onions near the stove", None,
        )
        labels = [g.label for g in groups]
        assert "slices" in labels
        assert "onions" in labels
        assert all(g.window is None for g in groups)


class TestDeriveEventWindows:

    CONT = {"+10s": "lifts the cup", "+20s": "pours water",
            "+30s": "sets it down"}

    def test_first_chunk_gets_first_anchor(self):
        events = derive_event_windows(self.CONT, 0.0, 10.0)
        assert len(events) == 1
        assert events[0]["phrase"] == "lifts the cup"
        assert events[0]["start"] == pytest.approx(0.0)
        assert events[0]["end"] == pytest.approx(1.0)

    def test_straddling_chunk_splits_anchors(self):
        events = derive_event_windows(self.CONT, 5.0, 10.0)
        assert [e["phrase"] for e in events] == [
            "lifts the cup", "pours water",
        ]
        assert events[0]["start"] == pytest.approx(0.0)
        assert events[0]["end"] == pytest.approx(0.5)
        assert events[1]["start"] == pytest.approx(0.5)
        assert events[1]["end"] == pytest.approx(1.0)

    def test_chunk_beyond_anchors_is_empty(self):
        assert derive_event_windows(self.CONT, 40.0, 10.0) == []

    def test_garbage_keys_ignored(self):
        events = derive_event_windows(
            {"soon": "x", "+10s": "y"}, 0.0, 10.0,
        )
        assert len(events) == 1 and events[0]["phrase"] == "y"

    def test_empty_inputs(self):
        assert derive_event_windows({}, 0.0, 10.0) == []
        assert derive_event_windows(self.CONT, 0.0, 0.0) == []


class TestWindowToFrames:

    def test_full_window(self):
        assert window_to_frames(0.0, 1.0, 10) == (0, 9)

    def test_half_window(self):
        f0, f1 = window_to_frames(0.5, 1.0, 10)
        assert f0 == 5 and f1 == 9

    def test_tiny_window_never_empty(self):
        f0, f1 = window_to_frames(0.49, 0.51, 10)
        assert f0 <= f1

    def test_single_frame(self):
        assert window_to_frames(0.0, 1.0, 1) == (0, 0)


# ===========================================================================
# Losses
# ===========================================================================

class TestSalienceLoss:

    def test_satisfied_group_has_low_loss(self):
        rel = torch.zeros(1, 100)
        rel[0, 40:45] = 1.0
        assert salience_loss(rel, top_frac=0.02).item() < 0.05

    def test_ignored_group_has_high_loss(self):
        rel = torch.zeros(1, 100)
        assert salience_loss(rel, top_frac=0.02).item() == pytest.approx(1.0)

    def test_gradient_flows(self):
        rel = torch.rand(2, 50, requires_grad=True)
        loss = salience_loss(rel)
        loss.backward()
        assert rel.grad is not None
        assert torch.isfinite(rel.grad).all()

    def test_empty_is_zero(self):
        assert salience_loss(torch.zeros(0, 10)).item() == 0.0


class TestOrderingLoss:

    def test_mass_inside_window_zero_loss(self):
        mass = torch.zeros(1, 10)
        mass[0, 7:] = 1.0
        loss = ordering_loss(mass, [(0.7, 1.0)])
        assert loss.item() == pytest.approx(0.0, abs=1e-5)

    def test_mass_outside_window_high_loss(self):
        mass = torch.zeros(1, 10)
        mass[0, :3] = 1.0
        loss = ordering_loss(mass, [(0.7, 1.0)])
        assert loss.item() == pytest.approx(1.0, abs=1e-5)

    def test_none_windows_skipped(self):
        mass = torch.rand(2, 10)
        assert ordering_loss(mass, [None, None]).item() == 0.0

    def test_gradient_flows(self):
        mass = torch.rand(1, 10, requires_grad=True)
        loss = ordering_loss(mass, [(0.0, 0.5)])
        loss.backward()
        assert mass.grad is not None


# ===========================================================================
# Plugin gating & guards
# ===========================================================================

class TestPluginSetupGuards:

    GEOMETRY = dict(
        num_latent_frames=21,
        spatial_tokens_per_frame=1560,
        context_latent_frames=11,
    )

    def test_inactive_without_geometry(self):
        plugin = IntentAlignPlugin({"enabled": True})
        plugin.setup(_FakePipe(), num_frames=81, prompt="a person cooks")
        assert not plugin._active

    def test_inactive_without_prompt(self):
        plugin = IntentAlignPlugin({"enabled": True})
        plugin.setup(_FakePipe(), num_frames=81, **self.GEOMETRY)
        assert not plugin._active

    def test_inactive_without_context_frames_in_guide_mode(self):
        plugin = IntentAlignPlugin({"enabled": True, "mode": "guide"})
        geo = dict(self.GEOMETRY)
        geo.pop("context_latent_frames")
        plugin.setup(_FakePipe(), num_frames=81,
                     prompt="a person cooks", **geo)
        assert not plugin._active

    def test_active_with_full_setup(self):
        plugin = IntentAlignPlugin({"enabled": True})
        pipe = _FakePipe()
        plugin.setup(
            pipe, num_frames=81,
            prompt="the person pours water into the glass",
            intent_events=[
                {"phrase": "pours water", "start": 0.0, "end": 0.5},
            ],
            **self.GEOMETRY,
        )
        assert plugin._active
        assert len(plugin.groups) == 1
        assert plugin.groups[0].window == (0.0, 0.5)
        plugin.teardown(pipe)
        assert not plugin._active

    def test_keyword_fallback_when_no_events(self):
        plugin = IntentAlignPlugin({"enabled": True})
        plugin.setup(
            _FakePipe(), num_frames=81,
            prompt="the person pours water into the glass",
            **self.GEOMETRY,
        )
        assert plugin._active
        assert len(plugin.groups) >= 2  # pours, water, glass...

    def test_query_blocks_clamped_to_model_depth(self):
        plugin = IntentAlignPlugin({"enabled": True, "query_blocks": 99})
        plugin.setup(
            _FakePipe(n_blocks=4), num_frames=81,
            prompt="the person pours water", **self.GEOMETRY,
        )
        assert plugin._query_blocks == 4


class TestPluginWrapFiltering:

    def _active_plugin(self, query_blocks=6):
        plugin = IntentAlignPlugin(
            {"enabled": True, "query_blocks": query_blocks},
        )
        plugin.setup(
            _FakePipe(n_blocks=40), num_frames=81,
            prompt="the person pours water",
            num_latent_frames=21, spatial_tokens_per_frame=1560,
            context_latent_frames=11,
        )
        return plugin

    def test_wraps_shallow_cross_attention_only(self):
        plugin = self._active_plugin(query_blocks=6)
        orig = object()
        assert plugin.wrap_attn_processor(
            orig, 2, "blocks.2.attn2.processor") is not None
        assert plugin.wrap_attn_processor(
            orig, 2, "blocks.2.attn1.processor") is None       # self-attn
        assert plugin.wrap_attn_processor(
            orig, 10, "blocks.10.attn2.processor") is None     # too deep
        assert plugin.wrap_attn_processor(
            orig, 1, "vace_blocks.1.attn2.processor") is None  # VACE stream
        assert plugin.wrap_attn_processor(
            orig, -1, "attn2.processor") is None               # unknown block

    def test_active_step_range_gating(self):
        plugin = IntentAlignPlugin(
            {"enabled": True, "active_step_range": [0.0, 0.5]},
        )
        plugin._num_steps = 30
        assert plugin._in_active_range(0)
        assert plugin._in_active_range(15)
        assert not plugin._in_active_range(16)


class TestGenRegionMask:

    def test_mask_selects_generated_frames(self):
        plugin = IntentAlignPlugin({"enabled": True})
        plugin.num_latent_frames = 21
        plugin.context_latent_frames = 11
        latents = torch.zeros(1, 16, 21, 30, 52)
        mask = plugin._gen_region_mask(latents)
        assert mask.shape == (21,)
        assert not mask[:11].any()
        assert mask[11:].all()

    def test_mask_handles_prepended_reference_frames(self):
        plugin = IntentAlignPlugin({"enabled": True})
        plugin.num_latent_frames = 21
        plugin.context_latent_frames = 11
        latents = torch.zeros(1, 16, 22, 30, 52)  # +1 reference frame
        mask = plugin._gen_region_mask(latents)
        assert not mask[:12].any()
        assert mask[12:].all()


class TestCallbackTensorInputs:

    def test_bidirectional_requests_prompt_embeds(self):
        assert IntentAlignPlugin(
            {"enabled": True, "bidirectional": True},
        ).extra_callback_tensor_inputs() == ["prompt_embeds"]
        assert IntentAlignPlugin(
            {"enabled": True},
        ).extra_callback_tensor_inputs() == []

    def test_stack_aggregates_requests(self):
        from models.vid_gen.plugins.base import PluginStack
        stack = PluginStack([
            IntentAlignPlugin({"enabled": True, "bidirectional": True}),
            IntentAlignPlugin({"enabled": True, "bidirectional": True}),
        ])
        assert stack.extra_callback_tensor_inputs() == ["prompt_embeds"]

    def test_on_step_end_passthrough_when_inactive(self):
        plugin = IntentAlignPlugin({"enabled": True})
        kwargs = {"latents": torch.zeros(1, 16, 21, 4, 4)}
        out = plugin.on_step_end(None, 0, None, kwargs)
        assert out is kwargs
