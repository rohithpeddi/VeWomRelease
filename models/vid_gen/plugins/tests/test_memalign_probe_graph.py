"""
CPU unit tests for MemAlign's probe-graph reductions (D3 / F1a / F1b).

These cover the two context managers the guided probe now runs inside —
``_vace_prefix`` (fix F1b) and ``_params_frozen`` (fix F1a) — plus the
VACE hint-consumption rule they rely on.  No GPU and no diffusers
required: the transformer is mocked down to the structure the rule
actually depends on.

Why these exist
---------------
The probe used to OOM on 100% of guide-capable Wan chunks because
``WanVACETransformer3DModel.forward`` runs *every* ``vace_block`` before
the main loop, each one taking ``hidden_states`` as an argument and so
building graph — measured at 6.14 GB apiece, dying in block 6 of 8
before a single main block ran.  Only the hints for ``vace_layers``
entries at or below the probe's exit block are ever consumed, so the
rest are pure waste.  ``_vace_prefix`` drops them.

The prune is exact rather than approximate, and these tests pin the two
properties that make it so:

  1. the kept count equals the number of hints the main loop will pop;
  2. the original ``vace_blocks`` is restored even when the probe raises.

Run:
    pytest models/vid_gen/plugins/tests/test_memalign_probe_graph.py -v
"""

import pytest

torch = pytest.importorskip("torch")

from models.vid_gen.plugins.memalign import MemAlignPlugin  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

WAN_VACE_LAYERS = [0, 5, 10, 15, 20, 25, 30, 35]


class _Config:
    def __init__(self, vace_layers):
        self.vace_layers = list(vace_layers)


class _FakeVACETransformer(torch.nn.Module):
    """Only the structure ``_vace_prefix`` inspects."""

    def __init__(self, vace_layers=WAN_VACE_LAYERS, n_main=40):
        super().__init__()
        self.config = _Config(vace_layers)
        self.vace_blocks = torch.nn.ModuleList(
            [torch.nn.Linear(4, 4) for _ in vace_layers]
        )
        self.blocks = torch.nn.ModuleList(
            [torch.nn.Linear(4, 4) for _ in range(n_main)]
        )


def _hints_popped(vace_layers, exit_block):
    """How many hints the upstream main loop pops before the exit.

    Mirrors ``for i, block in enumerate(self.blocks): ... if i in
    self.config.vace_layers: control_hidden_states_list.pop()`` with the
    probe's forward hook firing after ``blocks[exit_block]``.
    """
    return sum(1 for i in range(exit_block + 1) if i in vace_layers)


# ---------------------------------------------------------------------------
# _vace_prefix — the kept count matches what the main loop consumes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("exit_block", list(range(0, 40)))
def test_kept_blocks_equal_hints_popped(exit_block):
    """The prune must keep exactly as many hints as the loop pops.

    One too few and ``pop()`` raises on an empty list; one too many is
    wasted graph, which is the bug being fixed.
    """
    tf = _FakeVACETransformer()
    expected = _hints_popped(WAN_VACE_LAYERS, exit_block)

    with MemAlignPlugin._vace_prefix(tf, exit_block) as kept:
        effective = len(tf.vace_blocks)

    # kept is None when the manager declines to touch anything, which it
    # only does once every block is needed.
    assert effective == expected
    if kept is not None:
        assert kept == expected


def test_shipped_config_keeps_exactly_one_block():
    """probe_blocks=[2, 4] -> exit 4 -> only vace_blocks[0] is consumed.

    This is the case that takes the probe from OOM to 72.4 GB.
    """
    tf = _FakeVACETransformer()
    with MemAlignPlugin._vace_prefix(tf, 4) as kept:
        assert kept == 1
        assert len(tf.vace_blocks) == 1
    assert len(tf.vace_blocks) == len(WAN_VACE_LAYERS)


def test_exit_past_second_vace_layer_keeps_two():
    """Raising probe_blocks past 5 must widen the prefix, not break it."""
    tf = _FakeVACETransformer()
    with MemAlignPlugin._vace_prefix(tf, 5) as kept:
        assert kept == 2
        assert len(tf.vace_blocks) == 2


def test_deep_exit_declines_to_prune():
    """When every block is needed the manager must not touch the model."""
    tf = _FakeVACETransformer()
    original = tf.vace_blocks
    with MemAlignPlugin._vace_prefix(tf, 39) as kept:
        assert kept is None
        assert tf.vace_blocks is original


def test_kept_blocks_are_the_leading_prefix():
    """VACE blocks are chained, so only a LEADING prefix is valid."""
    tf = _FakeVACETransformer()
    first_two = [tf.vace_blocks[0], tf.vace_blocks[1]]
    with MemAlignPlugin._vace_prefix(tf, 5):
        assert list(tf.vace_blocks) == first_two


# ---------------------------------------------------------------------------
# _vace_prefix — restoration and unrecognised structures
# ---------------------------------------------------------------------------

def test_restores_after_exception():
    """A probe OOM must not leave the model permanently pruned."""
    tf = _FakeVACETransformer()
    original = tf.vace_blocks

    with pytest.raises(RuntimeError):
        with MemAlignPlugin._vace_prefix(tf, 4):
            assert len(tf.vace_blocks) == 1
            raise RuntimeError("probe blew up")

    assert tf.vace_blocks is original
    assert len(tf.vace_blocks) == len(WAN_VACE_LAYERS)


@pytest.mark.parametrize("mutate", ["no_vace", "no_config", "count_mismatch"])
def test_unrecognised_structure_is_left_alone(mutate):
    """Degrade loudly to today's behaviour rather than guess.

    A model whose vace_blocks and vace_layers disagree is not the
    structure the hint rule was derived from, so pruning it could drop a
    hint the main loop still pops.
    """
    tf = _FakeVACETransformer()
    if mutate == "no_vace":
        del tf.vace_blocks
    elif mutate == "no_config":
        tf.config = _Config([])
    else:
        tf.config = _Config(WAN_VACE_LAYERS[:-1])   # 7 layers, 8 blocks

    before = getattr(tf, "vace_blocks", None)
    with MemAlignPlugin._vace_prefix(tf, 4) as kept:
        assert kept is None
        assert getattr(tf, "vace_blocks", None) is before


def test_single_block_model_is_left_alone():
    """Nothing to prune when there is one block; keep >= len must decline."""
    tf = _FakeVACETransformer(vace_layers=[0])
    original = tf.vace_blocks
    with MemAlignPlugin._vace_prefix(tf, 4) as kept:
        assert kept is None
        assert tf.vace_blocks is original


# ---------------------------------------------------------------------------
# _params_frozen (F1a)
# ---------------------------------------------------------------------------

def test_params_frozen_reports_and_restores():
    """Freeze every trainable tensor, restore exactly those on exit."""
    tf = _FakeVACETransformer(vace_layers=[0, 5], n_main=2)
    total = sum(1 for _ in tf.parameters())

    with MemAlignPlugin._params_frozen(tf) as n_frozen:
        assert n_frozen == total
        assert not any(p.requires_grad for p in tf.parameters())

    assert all(p.requires_grad for p in tf.parameters())


def test_params_frozen_leaves_already_frozen_params_frozen():
    """Restoration must not *grant* requires_grad to a frozen tensor."""
    tf = _FakeVACETransformer(vace_layers=[0, 5], n_main=2)
    victim = next(iter(tf.parameters()))
    victim.requires_grad_(False)
    total = sum(1 for _ in tf.parameters())

    with MemAlignPlugin._params_frozen(tf) as n_frozen:
        assert n_frozen == total - 1

    assert not victim.requires_grad
    assert sum(1 for p in tf.parameters() if p.requires_grad) == total - 1


def test_params_frozen_restores_after_exception():
    tf = _FakeVACETransformer(vace_layers=[0], n_main=1)
    with pytest.raises(RuntimeError):
        with MemAlignPlugin._params_frozen(tf):
            raise RuntimeError("probe blew up")
    assert all(p.requires_grad for p in tf.parameters())


# ---------------------------------------------------------------------------
# The reduction is exact: gradients w.r.t. the latents are unchanged
# ---------------------------------------------------------------------------

def test_pruned_prefix_gives_identical_gradient():
    """Dropping unconsumed hints must not change d(loss)/dz.

    Mirrors the upstream shape: every vace block reads ``z``, the hint
    list is reversed and popped once per vace_layer at or below the
    exit, and the loss is taken on the hidden state at the exit.  Blocks
    whose hints are never popped contribute nothing to the loss, so
    removing them is exact rather than an approximation.
    """
    torch.manual_seed(0)
    vace_layers = [0, 5]
    n_vace = len(vace_layers)

    weights = [torch.randn(4, 4, dtype=torch.double) for _ in range(n_vace)]
    main_w = [torch.randn(4, 4, dtype=torch.double) for _ in range(3)]

    def run(keep, z):
        hints = []
        control = z
        for i in range(keep):
            control = torch.tanh(control @ weights[i])
            hints.append(control)
        hints = hints[::-1]

        h = z
        for i in range(3):                      # exit after main block 2
            h = torch.tanh(h @ main_w[i])
            if i in vace_layers:
                h = h + hints.pop()
        return h.pow(2).sum()

    z_full = torch.randn(2, 4, dtype=torch.double, requires_grad=True)
    z_prune = z_full.detach().clone().requires_grad_(True)

    # exit_block = 2 -> only vace_layers entry 0 is reached -> keep 1.
    assert _hints_popped(vace_layers, 2) == 1

    run(n_vace, z_full).backward()
    run(1, z_prune).backward()

    assert torch.allclose(z_full.grad, z_prune.grad, atol=0, rtol=0)
