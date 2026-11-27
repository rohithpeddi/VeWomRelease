"""Physion-Eval data pipeline for the physical-inconsistency fine-tune (setup/MLLM_FT_PHYSICS.md).

compile_labels        annotations -> the section 1 event contract, with label-source flags
crop_labels           the crop contract of section 2.7 (clip length leaks the generator)
make_splits           scene x generator cells, held-out mechanism x object cells
build_contrast_index  clean x glitched same-scene pairs
build_probes          cause-effect context probes, negative windows, injected-edit contrasts
build_mixture         the section 4.2 mixture, solved on TOKEN share
eval                  sections 6.1-6.4: detection, explanation, discrimination, selection
"""
