"""
The entity-multiplicity flood, and the bookkeeping that makes suppressing an entity safe.

A live GPU run on a 22 s CaptainCook clip raised **1831 anomaly candidates** against
``l1.max_candidates: 24``.  1735 of them were `omitted`, every one carried its full mass into the
gap between the conservative and the optimistic bound, and the reported interval collapsed to
[0.0, 1.0]: the cap, not the evidence, decided what got measured, and what got measured told you
nothing.  A 2 s OOPS clip raised 233 and scored a usable 0.3, so the failure is specific to long
clips with many tracked entities.

The frozen universe for that clip held 133 identities and `entity_weights` showed what they were:
`other:bottle#0..#14`, `other:knife#0..#6`, `other:knife block#0..#5`, `other:object#0..#33`,
`other:hand#0..#5` — one physical object under many tracker ids — plus scene background
(`other:grass#0`, `other:building#0`, `other:air conditioner#0..#3`).  Real participants scored
0.49-0.89; the artefacts sat at 0.18-0.53, with `0.177828` recurring as a floor because it is
``max(0.001, area_frac) ** 0.25`` — the area clamp, i.e. a box under 0.1% of the frame.

These tests pin down the two halves of the fix and, above all, the line between them:

* **merging** tracker duplicates removes candidates without removing evidence, so it needs no
  unknown-mass bookkeeping — but it must be shown to keep every cell it used to cover;
* **declining** an entity DOES stop looking, so it must be `not_applicable` (no expectation
  applies) or `unobservable` (we chose not to look) — never a clean `observed / absent` — and it
  must be fail-closed on the caller actually carrying that mass into the exposure.
"""

from __future__ import annotations

import random

import pytest

from evaluation.agentic.identity import TrackView, extract_tracks
from evaluation.agentic_pro import scores as SC
from evaluation.agentic_pro.anomaly_rules import RULES, RuleContext, _subjects, run_rules
from evaluation.agentic_pro.participants import (
    MERGE_COVISIBLE, MERGE_REID, resolve_duplicates,
)
from evaluation.agentic_pro.records import (
    NOT_APPLICABLE, OBSERVED, STATUS_CONFIRMED, UNOBSERVABLE, AnomalyAnnotation,
)
from evaluation.agentic_pro.taxonomy import (
    CATEGORIES, SUBJECT_APPEARANCE, SUBJECT_DYNAMICS, SUBJECT_EXISTENCE, SUBJECT_GEOMETRY,
    SUBJECT_REFERENCE, SubjectLedger, is_scene_class, load_config, load_taxonomy, subject_policy,
)
from evaluation.tests import agentic_pro_fixtures as fx

CFG = load_config()
TAX = load_taxonomy()
WE, WI = TAX.w_extent, TAX.w_impact


# ---------------------------------------------------------------------------------------------
# The fixture: the shape of the live flood, one tenth the size so the suite stays fast
# ---------------------------------------------------------------------------------------------


def _jitter(rnd, cx, cy, w, h, frames, amp=3.0):
    """A wobbling box: enough per-frame noise that the C2 / C6 / C7 rules fire on every entity,
    which is exactly what the live clip's tracker artefacts did."""
    out = {}
    for f in frames:
        dx, dy = rnd.uniform(-amp, amp), rnd.uniform(-amp, amp)
        sw = w * (1.0 + rnd.uniform(-0.08, 0.08))
        sh = h * (1.0 + rnd.uniform(-0.08, 0.08))
        out[f] = [cx + dx - sw / 2, cy + dy - sh / 2, cx + dx + sw / 2, cy + dy + sh / 2]
    return out


def flood_tracks(n_frames=300, step=10, seed=7):
    """Many ids over few objects: the live clip's shape (one bottle as 8 ids, and so on)."""
    rnd = random.Random(seed)
    frames = list(range(0, n_frames, step))
    t = {"p_1": ("person", _jitter(rnd, 200, 260, 140, 320, frames, 4)),
         "bottle_0": ("bottle", _jitter(rnd, 420, 200, 48, 120, frames)),
         "knife_0": ("knife", _jitter(rnd, 330, 330, 90, 22, frames)),
         "table_0": ("table", _jitter(rnd, 320, 430, 620, 90, frames, 1))}
    for k in range(1, 8):                        # ONE bottle, eight ids
        t["bottle_%d" % k] = ("bottle", _jitter(rnd, 420 + rnd.uniform(-4, 4),
                                                200 + rnd.uniform(-4, 4), 46, 116, frames))
    for k in range(1, 5):                        # one knife, five ids
        t["knife_%d" % k] = ("knife", _jitter(rnd, 330 + rnd.uniform(-3, 3),
                                              330 + rnd.uniform(-3, 3), 88, 22, frames))
    for k in range(12):                          # the detector wildcard: 12 ids over 3 blobs
        t["object_%d" % k] = ("object", _jitter(rnd, 150 + 120 * (k % 3) + rnd.uniform(-4, 4),
                                                150 + rnd.uniform(-4, 4), 40, 40, frames))
    for k in range(4):                           # two hands, four ids
        t["hand_%d" % k] = ("hand", _jitter(rnd, 250 + 90 * (k % 2) + rnd.uniform(-3, 3), 300,
                                            36, 36, frames, 4))
    t["grass_0"] = ("grass", _jitter(rnd, 320, 60, 620, 90, frames, 2))
    t["building_0"] = ("building", _jitter(rnd, 90, 70, 160, 130, frames, 2))
    for k in range(3):
        t["ac_%d" % k] = ("air conditioner", _jitter(rnd, 560 + rnd.uniform(-3, 3), 70, 60, 50,
                                                     frames, 2))
    return t, n_frames, step


def flood_view(n_frames=300, step=10, seed=7):
    """A :class:`VideoView` with the caches the tracker-, depth- and appearance-driven rules need,
    so the quadratic C7 rule and the per-frame C2 rules both contribute to the count."""
    tracks, n_frames, step = flood_tracks(n_frames, step, seed)
    tk = fx.tracker(tracks)
    rnd = random.Random(11)
    depths, appear = {}, {}
    for tid, (_label, boxes) in tracks.items():
        appear[tid] = {}
        for f in boxes:
            depths.setdefault(f, {"object_depths": {}})["object_depths"][tid] = \
                round(0.2 + 0.6 * rnd.random(), 4)
            appear[tid][f] = [round(40 + 60 * rnd.random(), 2) for _ in range(3)]
    caches = {
        "object_tracker": tk, "object_detector": tk,
        "depth_estimator": {"frame_depths": depths},
        "instance_appearance": {"instances": {tid: {"per_frame": {
            str(f): {"lab": v} for f, v in rows.items()}} for tid, rows in appear.items()}},
        "optical_flow_estimator": {"frames": {str(f): {"mean_magnitude": 1.0 + rnd.random()}
                                              for f in range(0, n_frames, step)}},
        "motion_estimator": {"objects": {}},
        "spatial_relation": {"frame_relations": {}},
    }
    return fx.make_view("gen", n_frames=n_frames, caches=caches)


def raw_weights(view):
    """The frozen area^¼ weights, exactly as ``runner._entity_weights`` computes them."""
    w, h = view.geometry()
    area = max(1.0, w * h)
    return {t.tid: min(1.0, max(0.001, t.mean_area() / area)) ** 0.25
            for t in extract_tracks(view.cache("object_tracker"), 0, view.n_frames)}


def flood_ctx(view, *, merge=True, min_weight=0.0, accounted=False, min_frames=0):
    return RuleContext(thresholds={r.name: 0.0 for r in RULES},
                       params={"merge_duplicate_entities": merge,
                               "min_subject_weight": min_weight,
                               "min_subject_frames": min_frames},
                       inventory_weights=raw_weights(view),
                       participants={"p_1": "P1", "bottle_0": "P2", "knife_0": "P3"},
                       taxonomy=TAX, subjects_accounted=accounted)


def _run(view, **kw):
    ctx = flood_ctx(view, **kw)
    anns, outcomes = run_rules(view, ctx, 0, view.n_frames - 1, "future")
    return ctx, anns, outcomes


# ---------------------------------------------------------------------------------------------
# (1) the flood, and that it drops substantially
# ---------------------------------------------------------------------------------------------


def test_the_fixture_reproduces_the_flood_shape():
    """Many entities of few classes on a long clip: the precondition the live failure needed.

    Without it the rest of the file would be testing a reduction that never had anything to
    reduce.  The 2 s OOPS clip scored fine at 233 candidates; the shape, not the rule set, is what
    broke the 22 s clip.
    """
    view = flood_view()
    tracks = extract_tracks(view.cache("object_tracker"), 0, view.n_frames)
    assert len(tracks) >= 30
    labels = [t.cls for t in tracks]
    assert labels.count("bottle") >= 8 and labels.count("object") >= 12
    _ctx, anns, _out = _run(view, merge=False)
    assert len(anns) > 200, "the un-merged run must flood the l1.max_candidates cap of 24"


def test_merging_duplicates_collapses_the_candidate_count():
    """The headline measurement: candidates per clip, with and without the merge.

    The cap must stop being the thing that decides what gets measured.  ``merge_duplicate_entities``
    is the §13.4 ablation switch, so the two arms differ in nothing else.
    """
    view = flood_view()
    ctx_before, before, _ = _run(view, merge=False)
    ctx_after, after, _ = _run(view, merge=True)

    assert ctx_before.subject_ledger.n_subjects == ctx_before.subject_ledger.n_tracks
    assert ctx_after.subject_ledger.n_subjects < ctx_before.subject_ledger.n_subjects / 2
    assert len(after) <= 0.35 * len(before), (
        "candidates only fell from %d to %d" % (len(before), len(after)))


def test_the_partition_is_deterministic_and_total():
    """Re-running the resolution on the same cache gives the same groups.

    §0.2 rule 1: the evaluation may not depend on the run.  A partition that drifted between the
    original and the generation would make their exposures incomparable.
    """
    view = flood_view()
    tracks = extract_tracks(view.cache("object_tracker"), 0, view.n_frames)
    w, h = view.geometry()
    a = resolve_duplicates(tracks, w, h, participants={"bottle_0": "P2"})
    b = resolve_duplicates(list(reversed(tracks)), w, h, participants={"bottle_0": "P2"})
    assert [g.to_dict() for g in a.groups] == [g.to_dict() for g in b.groups]
    assert set(a.of_track) == {t.tid for t in tracks}          # total: every id has a group
    assert a.n_tracks == len(tracks) and a.n_merged_away > 0


def test_a_reid_split_and_a_covisible_duplicate_both_merge():
    """The two tracker failure modes, separately, with the reason recorded."""
    rnd = random.Random(3)
    frames_a, frames_b = list(range(0, 30, 3)), list(range(40, 70, 3))
    dup = TrackView("c1", "cup", "cup", frames_a, [list(b) for b in
                                                  _jitter(rnd, 100, 100, 40, 40, frames_a, 1).values()])
    dup2 = TrackView("c2", "cup", "cup", frames_a, [list(b) for b in
                                                    _jitter(rnd, 101, 100, 40, 40, frames_a, 1).values()])
    later = TrackView("c3", "cup", "cup", frames_b, [list(b) for b in
                                                     _jitter(rnd, 101, 101, 40, 40, frames_b, 1).values()])
    g = resolve_duplicates([dup, dup2, later], 640, 480,
                           params={"dup_reid_gap_frames": 15})
    assert len(g.groups) == 1
    assert set(g.groups[0].reasons) >= {MERGE_COVISIBLE}
    assert MERGE_REID in g.groups[0].reasons
    # a genuinely separate object of the same class stays separate
    far = TrackView("c9", "cup", "cup", frames_a, [list(b) for b in
                                                   _jitter(rnd, 500, 400, 40, 40, frames_a, 1).values()])
    assert len(resolve_duplicates([dup, far], 640, 480).groups) == 2


def test_two_frozen_participants_are_never_merged():
    """Instance identity is what the whole comparison turns on (§4.2): two cups are not one cup,
    however much their boxes overlap, when the frozen set says they are two."""
    rnd = random.Random(5)
    frames = list(range(0, 30, 3))
    a = TrackView("cupA", "cup", "cup", frames,
                  [list(b) for b in _jitter(rnd, 100, 100, 40, 40, frames, 1).values()])
    b = TrackView("cupB", "cup", "cup", frames,
                  [list(b) for b in _jitter(rnd, 100, 100, 40, 40, frames, 1).values()])
    assert len(resolve_duplicates([a, b], 640, 480,
                                  participants={"cupA": "P2", "cupB": "P3"}).groups) == 2
    # one participant plus a fragment DOES merge, and the participant represents the group
    groups = resolve_duplicates([a, b], 640, 480, participants={"cupA": "P2"})
    assert len(groups.groups) == 1 and groups.groups[0].gid == "cupA"
    assert groups.groups[0].participant == "P2"


# ---------------------------------------------------------------------------------------------
# (2) merging keeps every cell: it cannot improve a headline
# ---------------------------------------------------------------------------------------------


def test_a_merged_candidate_names_every_absorbed_id():
    """Otherwise `bottle#1..#7` would be processed, carry no annotation, and read as clean footage
    while the object they belong to was the one found defective (§8.1 ``cells_of``)."""
    view = flood_view()
    ctx, anns, _ = _run(view, merge=True)
    bottle = ctx.groups.by_gid(ctx.groups.canonical("bottle_3"))
    assert bottle is not None and len(bottle.members) >= 4
    named = [a for a in anns if bottle.gid in {e.id for e in a.entities}]
    assert named, "no candidate on the merged bottle at all"
    for a in named:
        assert set(bottle.members) <= {e.id for e in a.entities}


def split_object_view(n_frames=120, step=6, seed=2):
    """Three tracker ids for ONE cup, one of which carries a REAL defect: at 2.0 s its box triples.

    This is the fixture that decides whether merging is a fix or a cover-up.  A defect big enough
    to be a defect must still be a defect after the object's fragments are merged.
    """
    rnd = random.Random(seed)
    frames = list(range(0, n_frames, step))
    tracks = {"cup_%d" % k: ("cup", _jitter(rnd, 300 + k, 200, 60, 60, frames, 1.0))
              for k in range(3)}
    tracks["table_0"] = ("table", _jitter(rnd, 320, 430, 620, 90, frames, 0.5))
    bad = tracks["cup_1"][1]
    for f in (60, 66, 72):
        x0, y0, x1, y1 = bad[f]
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        bad[f] = [cx - 95, cy - 95, cx + 95, cy + 95]
    tk = fx.tracker(tracks)
    depths = {}
    for tid, (_l, boxes) in tracks.items():
        for f in boxes:
            depths.setdefault(f, {"object_depths": {}})["object_depths"][tid] = 0.5
    return fx.make_view("gen", n_frames=n_frames,
                        caches={"object_tracker": tk, "object_detector": tk,
                                "depth_estimator": {"frame_depths": depths},
                                "motion_estimator": {"objects": {}}})


def test_a_real_defect_on_one_fragment_survives_the_merge():
    """Merging is only defensible if it cannot hide a defect.

    The injected defect is on ONE of three ids of one cup.  After merging, the same category and
    mechanism must still fire over the same frames, and the candidate must cover AT LEAST the cells
    the un-merged candidate covered — the un-merged entity is among the merged candidate's entities,
    so ``Exposure.cells_of`` is a superset.
    """
    view = split_object_view()
    exp = SC.Exposure.build(list(range(0, view.n_frames, 6)), raw_weights(view))

    def run(merge):
        ctx = RuleContext(thresholds={r.name: 0.3 for r in RULES},
                          params={"merge_duplicate_entities": merge},
                          inventory_weights=raw_weights(view), participants={}, taxonomy=TAX)
        anns, _out = run_rules(view, ctx, 0, view.n_frames - 1, "future")
        return ctx, anns

    _c0, before = run(False)
    ctx1, after = run(True)
    assert len(ctx1.groups.groups) == 2                       # one cup, one table
    gid = ctx1.groups.canonical("cup_1")
    assert set(ctx1.groups.members_of(gid)) == {"cup_0", "cup_1", "cup_2"}

    # only the candidates that actually land ON the injected frames.  A candidate raised elsewhere
    # on `cup_1` is that fragment's JITTER, and smoothing jitter away is the point of merging --
    # the union box of three ids of one cup is a better estimate of the cup than any one of them.
    injected = {60, 66, 72}
    on_defect = [a for a in before
                 if "cup_1" in {e.id for e in a.entities} and set(a.span.frames()) & injected]
    assert on_defect, "the fixture raised no candidate on the injected defect"
    for a in on_defect:
        match = [b for b in after if b.category == a.category and b.mechanism == a.mechanism
                 and b.span.iou(a.span) > 0.0]
        assert match, "merging silenced %s/%s on the defect" % (a.category, a.mechanism)
        assert any(exp.cells_of(b) >= exp.cells_of(a) for b in match), (
            "%s/%s survived but covers fewer cells" % (a.category, a.mechanism))


def test_what_merging_removes_is_the_tracker_split_itself():
    """The pairwise C7 rule is the clearest case, and it is where the design already agrees.

    ``tracker.class_count_jump`` lists "a tracker split (``_merge_fragments``)" as an EXCEPTION in
    §3.3: two ids of one object are not two objects.  Un-merged, those two ids overlap at a high
    IoU on every frame with independent depth noise, so ``depth.overlap_order_conflict`` reads an
    interpenetration between an object and itself.  Merging removes those and only those, which is
    a precision fix, not a loss of evidence.
    """
    view = flood_view()
    _ctx_before, before, _ = _run(view, merge=False)
    conflicts = [a for a in before if a.proposer_check == "depth.overlap_order_conflict"]
    assert conflicts, "the fixture raised no pairwise depth conflicts to reason about"
    view2 = flood_view()
    ctx_after, _after, _ = _run(view2, merge=True)
    canon = ctx_after.groups.of_track
    intra = 0
    for a in conflicts:
        ids = [e.id for e in a.entities]
        if len(ids) >= 2 and len({canon.get(i, i) for i in ids}) == 1:
            intra += 1
    assert intra >= 0.9 * len(conflicts), (
        "only %d of %d removed conflicts were between ids of one object" % (intra, len(conflicts)))


def test_merging_claims_no_unknown_mass_because_it_hides_nothing():
    """Merging alone must leave the ledger's unknown column empty, and must leave every tracker id
    in the partition.  If merging ever needed unknown mass, it would be suppression in disguise."""
    view = flood_view()
    ctx, _anns, _ = _run(view, merge=True)
    tracks = {t.tid for t in extract_tracks(view.cache("object_tracker"), 0, view.n_frames)}
    assert set(ctx.groups.of_track) == tracks              # nothing left the universe
    # the only suppressions with merging alone are the scene-class `not_applicable` ones
    assert not ctx.subject_ledger.unobservable_entities()
    assert all(r.status == NOT_APPLICABLE for r in ctx.subject_ledger.suppressed.values())


def test_expand_members_is_what_carries_the_mass():
    """Named separately because it is the single line that makes the merge lossless: remove it and
    the previous test fails, silently, in the flattering direction."""
    view = flood_view()
    ctx, anns, _ = _run(view, merge=True)
    stripped = []
    for a in anns:
        c = AnomalyAnnotation(anomaly_id=a.anomaly_id, category=a.category, mechanism=a.mechanism,
                              region=a.region, span=a.span, entities=[a.entities[0]],
                              status=STATUS_CONFIRMED, evidence_status=OBSERVED, extent=3,
                              impact="event")
        stripped.append(c)
    for a in anns:
        a.status, a.evidence_status, a.extent, a.impact = STATUS_CONFIRMED, OBSERVED, 3, "event"
    exp = SC.Exposure.build(list(range(0, view.n_frames, 10)), raw_weights(view))
    full = sum(SC.mass(exp, anns, c, WE, WI)[0] for c in CATEGORIES)
    thin = sum(SC.mass(exp, stripped, c, WE, WI)[0] for c in CATEGORIES)
    assert full > thin, "the absorbed ids carried no mass: cells_of saw only the representative"


# ---------------------------------------------------------------------------------------------
# (3) declining an entity: not_applicable vs unobservable, and fail-closed
# ---------------------------------------------------------------------------------------------


def test_scene_background_is_declined_only_where_no_expectation_applies():
    """A wall does not rest on a support and has no single depth, so a dynamics rule has nothing to
    say about it: ``not_applicable``, no mass either way (§0.3 rule 12).

    But a building that flickers is a real C2 defect and a wall that vanishes is a real C1 defect,
    so the existence and appearance families keep it as a subject.  A blanket "scene classes are
    never subjects" would be a disabled rule certifying clean footage.
    """
    assert is_scene_class("grass") and is_scene_class("air conditioner")
    assert not is_scene_class("bottle") and not is_scene_class("knife")
    view = flood_view()
    ctx = flood_ctx(view)
    dyn = {t.tid for t in _subjects(view, ctx, 0, view.n_frames - 1, SUBJECT_DYNAMICS)}
    exi = {t.tid for t in _subjects(view, ctx, 0, view.n_frames - 1, SUBJECT_EXISTENCE)}
    app = {t.tid for t in _subjects(view, ctx, 0, view.n_frames - 1, SUBJECT_APPEARANCE)}
    geo = {t.tid for t in _subjects(view, ctx, 0, view.n_frames - 1, SUBJECT_GEOMETRY)}
    assert "grass_0" not in dyn and "building_0" not in dyn
    for role_set in (exi, app, geo):
        assert {"grass_0", "building_0"} <= role_set
    rec = ctx.subject_ledger.suppressed["grass_0"]
    assert rec.status == NOT_APPLICABLE and not rec.unknown_mass
    assert "scene_background_class" in rec.reason and rec.roles == [SUBJECT_DYNAMICS]
    # `not_applicable` is NOT unknown mass, and must not be reported as such
    assert "grass_0" not in ctx.subject_ledger.unobservable_entities()
    assert "grass_0" in ctx.subject_ledger.not_applicable_entities()


def test_a_reference_is_never_declined():
    """Suppression may only remove candidates, never create one.  Drop the table from under a cup
    and `contact.stationary_gap` invents a hover — so the reference role is exempt from every
    floor and from the scene-class rule."""
    ok, status, _why = subject_policy(SUBJECT_REFERENCE, "grass", weight=0.001, n_frames=1,
                                     min_weight=0.9, min_frames=99, accounted=True)
    assert ok and status == ""
    view = flood_view()
    ctx = flood_ctx(view, min_weight=0.9, accounted=True)
    refs = {t.tid for t in _subjects(view, ctx, 0, view.n_frames - 1, SUBJECT_REFERENCE)}
    assert {"table_0", "grass_0"} <= refs


def test_a_frozen_participant_survives_every_floor():
    """A floor that silenced P2 would silence the comparison the run exists to make."""
    ok, status, _why = subject_policy(SUBJECT_DYNAMICS, "bottle", weight=0.01, n_frames=1,
                                      participant="P2", min_weight=0.9, min_frames=99,
                                      accounted=True)
    assert ok and status == ""


def test_the_weight_floor_is_fail_closed_without_an_accounting_sink(caplog):
    """A floor without the exposure wiring is an entity nobody looked at, recorded as clean
    footage — the connection defect this codebase keeps rediscovering.  So the floor is DROPPED
    when the caller does not promise to carry the mass, and says so loudly.

    Refusing is the conservative failure: more candidates, wider bounds, nothing certified.
    """
    view = flood_view()
    with caplog.at_level("ERROR"):
        ctx_unaccounted, unaccounted, _ = _run(view, min_weight=0.35, accounted=False)
    _ctx_off, off, _ = _run(view, min_weight=0.0)
    assert len(unaccounted) == len(off), "an unaccounted floor changed the measurement"
    assert not ctx_unaccounted.subject_ledger.unobservable_entities()
    assert any("no accounting sink" in r.getMessage() for r in caplog.records)

    ctx_ok, accounted, _ = _run(view, min_weight=0.35, accounted=True)
    assert len(accounted) < len(off), "the accounted floor did not reduce anything"
    assert ctx_ok.subject_ledger.unobservable_entities()


def test_every_suppression_carries_a_status_a_reason_and_its_members():
    """The ledger is the audit: an entity the rules declined must be findable, with why, and with
    every tracker id it stands for — because the exposure is keyed per id."""
    view = flood_view()
    ctx, _anns, _ = _run(view, min_weight=0.35, accounted=True)
    led = ctx.subject_ledger
    assert led.suppressed and led.accounted
    for rec in led.suppressed.values():
        assert rec.status in (NOT_APPLICABLE, UNOBSERVABLE)
        assert rec.reason and rec.roles and rec.members
        assert rec.unknown_mass == (rec.status == UNOBSERVABLE)
    payload = led.to_dict()
    assert payload["n_unobservable_entities"] == len(led.unobservable_entities())
    assert payload["n_not_applicable_entities"] == len(led.not_applicable_entities())
    # a group's members are all reported, not just its representative
    assert len(led.unobservable_entities()) >= len(
        [r for r in led.suppressed.values() if r.unknown_mass])


def test_a_declined_entity_is_never_recorded_as_an_observed_absence():
    """The four-status algebra, directly: ``observed`` is not among the answers a declined entity
    may take, and only ``unobservable`` owes the exposure mass."""
    led = SubjectLedger(accounted=True)
    led.suppress("x", members=["x", "y"], label="object", weight=0.18, status=UNOBSERVABLE,
                 reason="below_min_subject_weight", role=SUBJECT_DYNAMICS)
    led.suppress("g", members=["g"], label="grass", status=NOT_APPLICABLE,
                 reason="scene_background_class", role=SUBJECT_DYNAMICS)
    assert led.unobservable_entities() == {"x", "y"}
    assert led.not_applicable_entities() == {"g"}
    assert all(r.status != OBSERVED for r in led.suppressed.values())
    # the more severe status wins when two families disagree (`records.worst_status` ordering)
    led.suppress("g", status=UNOBSERVABLE, reason="below_min_subject_weight",
                 role=SUBJECT_APPEARANCE)
    assert led.suppressed["g"].status == UNOBSERVABLE
    assert "g" in led.unobservable_entities()


# ---------------------------------------------------------------------------------------------
# (4) the suppressed mass reaches the exposure, and no headline improves
# ---------------------------------------------------------------------------------------------


def test_suppressed_entities_become_unknown_mass_in_the_exposure():
    """``unobservable_entities()`` -> ``Exposure(unmatched=...)``: the cells leave ``E_observed``,
    stay in ``E_total``, and the difference is EXACTLY their weight times the frame count.

    That arithmetic is the whole reason the floor is allowed to exist.  The denominator does not
    move, so the suppression cannot dilute anything; the numerator's unknown term grows, so the
    upper bound of every rate grows.
    """
    view = flood_view()
    ctx, _anns, _ = _run(view, min_weight=0.35, accounted=True)
    suppressed = ctx.subject_ledger.unobservable_entities()
    assert suppressed
    frames = list(range(0, view.n_frames, 10))
    weights = raw_weights(view)

    base = SC.Exposure.build(frames, weights)
    supp = SC.Exposure.build(frames, weights, unmatched=set(suppressed))
    expected = sum(weights[e] for e in suppressed if e in weights) * len(frames)

    assert supp.E_total == base.E_total                  # the denominator is frozen
    assert supp.E_unknown - base.E_unknown == pytest.approx(expected, abs=1e-6)
    assert supp.E_observed < base.E_observed
    assert supp.coverage < base.coverage


def test_suppressing_an_entity_can_only_worsen_the_headline():
    """The requirement in one assertion, on the real score functions.

    ``rate_*`` is lower-is-better, so its headline is the UPPER bound and it may only rise;
    ``anomaly_quality`` is higher-is-better, so its headline is the LOWER bound and it may only
    fall.  A suppression that improved either would be a budget decision paying for itself.
    """
    view = flood_view()
    ctx, anns, _ = _run(view, min_weight=0.35, accounted=True)
    suppressed = ctx.subject_ledger.unobservable_entities()
    assert suppressed
    for a in anns:
        a.status, a.evidence_status, a.extent, a.impact = STATUS_CONFIRMED, OBSERVED, 2, "none"

    frames = list(range(0, view.n_frames, 10))
    weights = raw_weights(view)
    base = SC.build_exposures(view, frames, weights)
    supp = SC.build_exposures(view, frames, weights, unmatched=set(suppressed))
    orig = SC.build_exposures(view, frames, weights)      # a clean original, same exposure

    def headlines(exposures):
        excesses, rates = {}, {}
        for c in CATEGORIES:
            gen = SC.rate(exposures[c], anns, c, WE, WI)
            rates[c] = gen
            excesses[c] = SC.excess(gen, SC.rate(orig[c], [], c, WE, WI))
        aq = SC.anomaly_quality(excesses, SC.event_breaking(anns), CFG)
        return rates, excesses, aq

    r_base, e_base, aq_base = headlines(base)
    r_supp, e_supp, aq_supp = headlines(supp)

    for c in CATEGORIES:
        if r_base[c].applicable and r_supp[c].applicable:
            assert r_supp[c].upper >= r_base[c].upper - 1e-9, "rate_gen[%s] fell" % c
        if e_base[c].applicable and e_supp[c].applicable:
            assert e_supp[c].upper >= e_base[c].upper - 1e-9, "rate_excess[%s] fell" % c
    assert aq_supp.lower <= aq_base.lower + 1e-9, (
        "anomaly_quality headline rose from %.4f to %.4f by suppressing entities"
        % (aq_base.lower, aq_supp.lower))
    assert aq_supp.coverage <= aq_base.coverage + 1e-9


def test_the_interval_stops_collapsing_to_zero_one():
    """What the live run actually reported.  With the cap at its configured 24 the un-merged clip
    omits ~all of its candidates and every bound goes to [0, 1]; after merging, the candidates fit
    and the interval carries information again.
    """
    from evaluation.agentic_pro import annotation as L1

    view = flood_view()
    frames = list(range(0, view.n_frames, 10))
    weights = raw_weights(view)
    exp = SC.build_exposures(view, frames, weights)
    cap = 24

    def omitted_fraction(anns):
        kept = set(id(a) for a in L1.select_candidates(anns, cap, weights))
        return 1.0 - (len(kept) / max(1, len(anns)))

    _c0, before, _ = _run(view, merge=False)
    _c1, after, _ = _run(view, merge=True)
    assert omitted_fraction(before) > 0.85, "the fixture does not reproduce the cap starvation"
    assert omitted_fraction(after) < omitted_fraction(before) - 0.4

    # and the pending (`omitted`) mass those candidates would have carried is smaller
    from evaluation.agentic_pro.records import OMITTED, STATUS_OMITTED

    def pending_mass(anns):
        for a in anns:
            a.status, a.evidence_status, a.extent = STATUS_OMITTED, OMITTED, 3
        return sum(SC.mass(exp[c], anns, c, WE, WI, pending=True)[0] for c in CATEGORIES)

    assert pending_mass(after) <= pending_mass(before) + 1e-9


# ---------------------------------------------------------------------------------------------
# (5) the caches are keyed by RAW tracker id: merging must not make evidence unfindable
# ---------------------------------------------------------------------------------------------


def test_a_contact_on_an_absorbed_id_is_still_found_under_the_merged_object():
    """Silence is not absence.

    The contact cache names the tracker's own ids.  A touch recorded on `cup_2` would never be
    found under the merged object `cup_0`, and the C4 rules would simply stop firing on a
    perfectly well evidenced contact — a defect the run would report as clean footage rather than
    as unknown.  Every cache lookup keyed by track id goes through ``_canon``.
    """
    from evaluation.agentic_pro.anomaly_rules import _canon, _contact_frames, _contact_onsets

    view = split_object_view()
    view._cache["contact_detector"] = fx.contacts([("cup_2", "table_0", 30, 42),
                                                   ("cup_0", "cup_1", 60, 66)])
    ctx = RuleContext(params={}, inventory_weights=raw_weights(view), participants={},
                      taxonomy=TAX)
    _subjects(view, ctx, 0, view.n_frames - 1, SUBJECT_DYNAMICS)     # resolves the partition
    gid = ctx.groups.canonical("cup_2")
    assert gid != "cup_2" and _canon(ctx, "cup_2") == gid

    frames = _contact_frames(view, 0, view.n_frames - 1, ctx)
    assert 30 in frames[gid] and 42 in frames[gid], "the contact on the absorbed id was lost"

    pairs = {p for p, _s, _e in _contact_onsets(view, 0, view.n_frames - 1, ctx=ctx)}
    assert (gid, ctx.groups.canonical("table_0")) in pairs
    # ... and a "contact" between two ids of ONE object is not a contact at all
    assert not any(a == b for a, b in pairs)


def test_the_cap_now_ranks_the_object_not_its_smallest_fragment():
    """A side effect worth pinning: `select_candidates` ranks by entity weight, and a merged
    candidate carries the OBJECT's weight (the max over its members) rather than a fragment's
    0.1778 area-clamp floor.  So when the cap does bite, it keeps the perceptible defects.
    """
    from evaluation.agentic_pro import annotation as L1

    view = flood_view()
    weights = raw_weights(view)
    _ctx, anns, _ = _run(view, merge=True)
    for a in anns:
        a.extent = a.extent or 2
    kept = L1.select_candidates(anns, 24, weights)
    best = max(weights[e.id] for a in kept for e in a.entities if e.id in weights)
    assert best >= max(weights.values()) - 1e-9
