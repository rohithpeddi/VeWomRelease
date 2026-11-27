# Paired ablation comparison — oops

## Variant axis (conditioning = anticipation_text, ref = baseline)
Reference **baseline**, common n = **229** segments (shared by all rows). Δ = row − reference, per-segment paired; stars use the BH-adjusted source-video-clustered q-value: `*` q<0.05, `**` q<0.01, `***` q<0.001.

| cell | composite | fidelity | plausibility | B | C | D | E | G | H_internal | I | J | K | L | comp win% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tedio+bachvid+memalign+ug_future | -0.0051 | -0.0021 | -0.0078 | +0.0007 | -0.0061 | +0.0005 | -0.0063 | -0.0052 | -0.0257 | +0.0006 | +0.0003 | +0.0000 | +0.0226 | 25% |
| tedio+bachvid+memalign | -0.0021 | -0.0019 | -0.0028 | +0.0007 | -0.0065 | -0.0024 | -0.0079 | -0.0010 | -0.0173 | +0.0016 | +0.0003 | +0.0000 | +0.0226 | 34% |
| tedio+bachvid | -0.0023 | -0.0017 | -0.0034 | +0.0007 | -0.0080 | -0.0001 | -0.0046 | +0.0017 | -0.0141 | +0.0004 | +0.0003 | +0.0000 | +0.0226 | 33% |
| tedio+ug_future | -0.0009 | -0.0017 | +0.0030 | +0.0000 | -0.0027 | +0.0015 | -0.0064 | +0.0037 | +0.0080 | -0.0005 | +0.0000 | +0.0000 | +0.0000 | 32% |
| tedio | -0.0017 | -0.0023 | -0.0008 | +0.0000 | -0.0058 | +0.0011 | -0.0089 | -0.0002 | +0.0010 | +0.0049 | +0.0000 | +0.0000 | +0.0000 | 34% |

## Conditioning axis (variant = FULL, ref = baseline)
Reference **baseline**, common n = **1415** segments (shared by all rows). Δ = row − reference, per-segment paired; stars use the BH-adjusted source-video-clustered q-value: `*` q<0.05, `**` q<0.01, `***` q<0.001.

| cell | composite | fidelity | plausibility | B | C | D | E | G | H_internal | I | J | K | L | comp win% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anticipation_text | -0.0031 | +0.0018 | -0.0016 | +0.0071 | +0.0044 | -0.0020 | +0.0152* | -0.0035 | +0.0031 | +0.0013 | -0.0138* | -0.0004 | -0.0035 | 48% |
| detection_text | -0.0006 | +0.0045* | -0.0050 | +0.0134** | +0.0041 | +0.0013 | +0.0073 | -0.0085 | -0.0072 | +0.0016 | -0.0055** | +0.0013 | +0.0280 | 50% |
| event_text | -0.0041 | +0.0030 | -0.0067 | +0.0106* | +0.0027 | +0.0010 | +0.0123 | -0.0145 | +0.0031 | +0.0005 | -0.0091* | +0.0020 | +0.0084 | 47% |
| interaction_chunked | -0.0022 | +0.0019 | -0.0026 | +0.0112* | +0.0019 | -0.0014 | +0.0083 | -0.0072 | +0.0074 | +0.0002 | -0.0104* | +0.0016 | +0.0163 | 48% |
| sg_chunked | -0.0025 | +0.0023 | -0.0042 | +0.0091 | +0.0061 | -0.0003 | +0.0089 | -0.0077 | +0.0007 | +0.0074 | -0.0104* | -0.0003 | -0.0005 | 46% |

## Add-on pairs (two-way intersections)
Reference **per-pair base cell**, common n = per-pair intersections. Δ = row − reference, per-segment paired; stars use the BH-adjusted source-video-clustered q-value: `*` q<0.05, `**` q<0.01, `***` q<0.001.

| cell | composite | fidelity | plausibility | B | C | D | E | G | H_internal | I | J | K | L | comp win% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anticipation_text__tedio+bachvid+memalign -> anticipation_text__tedio+bachvid+memalign+ug_future | -0.0025 | +0.0001 | -0.0050 | +0.0000 | -0.0003 | +0.0029 | +0.0017 | -0.0043 | -0.0096 | +0.0028 | +0.0000 | +0.0000 | +0.0000 | 31% |
| anticipation_text__tedio -> anticipation_text__tedio+ug_future | +0.0014 | +0.0006 | +0.0038 | -0.0000 | +0.0026 | +0.0005 | +0.0025 | +0.0039 | +0.0061 | -0.0052 | +0.0000 | +0.0000 | +0.0000 | 36% |
| sg_chunked__tedio+bachvid+memalign -> sg_chunked__tedio+bachvid+memalign+intent_align | +0.0027 | -0.0010 | +0.0044 | +0.0000 | -0.0074 | +0.0019 | -0.0135 | +0.0094 | -0.0152 | +0.0075 | +0.0000 | +0.0000 | +0.0000 | 31% |
