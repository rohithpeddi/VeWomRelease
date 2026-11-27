# Paired ablation comparison — captaincook

## Variant axis (conditioning = anticipation_text, ref = baseline)
Reference **baseline**, common n = **18** segments (shared by all rows). Δ = row − reference, per-segment paired; stars use the BH-adjusted source-video-clustered q-value: `*` q<0.05, `**` q<0.01, `***` q<0.001.

| cell | composite | fidelity | plausibility | B | C | D | E | G | H_internal | I | J | K | L | comp win% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tedio+bachvid+memalign+ug_future | -0.0054 | -0.0034 | -0.0038 | -0.0101 | -0.0060 | -0.0131 | +0.0069 | -0.0114 | +0.0008 | +0.0034 | +0.0054 | +0.0016 | -0.0007 | 44% |
| tedio+bachvid+memalign | -0.0050 | -0.0013 | -0.0066 | -0.0101 | +0.0011 | -0.0098 | +0.0145 | -0.0095 | -0.0165 | -0.0002 | +0.0054 | +0.0016 | -0.0007 | 44% |
| tedio+bachvid | -0.0104 | -0.0039 | -0.0129 | -0.0101 | -0.0043 | -0.0085 | -0.0003 | -0.0297 | -0.0071 | -0.0041 | +0.0054 | +0.0016 | -0.0007 | 44% |
| tedio+ug_future | -0.0026 | -0.0032 | -0.0008 | +0.0000 | -0.0048 | +0.0018 | -0.0249 | +0.0041 | -0.0125 | +0.0140 | +0.0000 | +0.0000 | +0.0000 | 53% |
| tedio | +0.0014 | +0.0000 | +0.0036 | +0.0000 | -0.0024 | -0.0025 | +0.0028 | +0.0142 | -0.0100 | +0.0022 | +0.0000 | +0.0000 | +0.0000 | 62% |

## Conditioning axis (variant = FULL, ref = baseline)
Reference **baseline**, common n = **118** segments (shared by all rows). Δ = row − reference, per-segment paired; stars use the BH-adjusted source-video-clustered q-value: `*` q<0.05, `**` q<0.01, `***` q<0.001.

| cell | composite | fidelity | plausibility | B | C | D | E | G | H_internal | I | J | K | L | comp win% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anticipation_text | -0.0058 | -0.0064 | -0.0072 | -0.0268 | +0.0056 | -0.0064 | +0.0105 | -0.0107 | -0.0134 | -0.0036 | -0.0054 | -0.0066* | -0.0071 | 45% |
| detection_text | -0.0147** | -0.0189** | -0.0133* | -0.0463** | -0.0040 | -0.0119** | -0.0126 | -0.0250* | -0.0150 | -0.0021 | -0.0107* | -0.0111** | -0.0552** | 38% |
| event_text | -0.0092 | -0.0130** | -0.0066 | -0.0341* | +0.0040 | -0.0088 | -0.0071 | -0.0092 | -0.0091 | +0.0015 | -0.0083 | -0.0086** | -0.0378** | 46% |
| interaction_chunked | -0.0047 | -0.0050 | -0.0047 | -0.0159 | +0.0031 | -0.0009 | -0.0059 | -0.0084 | -0.0036 | -0.0024 | -0.0037 | -0.0060* | -0.0160 | 45% |
| sg_chunked | -0.0091 | -0.0086 | -0.0109 | -0.0320 | +0.0078 | -0.0056 | +0.0046 | -0.0169 | -0.0173 | -0.0135 | -0.0061 | -0.0070* | -0.0096 | 40% |

## Add-on pairs (two-way intersections)
Reference **per-pair base cell**, common n = per-pair intersections. Δ = row − reference, per-segment paired; stars use the BH-adjusted source-video-clustered q-value: `*` q<0.05, `**` q<0.01, `***` q<0.001.

| cell | composite | fidelity | plausibility | B | C | D | E | G | H_internal | I | J | K | L | comp win% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| anticipation_text__tedio+bachvid+memalign -> anticipation_text__tedio+bachvid+memalign+ug_future | -0.0024 | -0.0040 | +0.0011 | -0.0002 | -0.0233 | -0.0021 | -0.0272 | -0.0092 | +0.0216* | +0.0071 | +0.0000 | -0.0004 | -0.0000 | 52% |
| anticipation_text__tedio -> anticipation_text__tedio+ug_future | -0.0039 | -0.0032 | -0.0042 | +0.0000 | -0.0028 | +0.0045 | -0.0277 | -0.0108 | -0.0002 | +0.0118 | +0.0000 | +0.0000 | +0.0000 | 27% |
| sg_chunked__tedio+bachvid+memalign -> sg_chunked__tedio+bachvid+memalign+intent_align | -0.0008 | -0.0009 | -0.0032 | +0.0000 | -0.0003 | +0.0011 | +0.0215 | -0.0030 | -0.0101 | -0.0128 | +0.0000 | +0.0000 | +0.0000 | 40% |
