# Adaptive-merge pilot: full-scene results (protocol section 9, commit 92e3042)

**Decision under the frozen rule: FAIL**

| condition | met |
|---|---|
| mean_dL_lt0 | False |
| garden_dL_lt0 | False |
| room_dL_lt0 | False |
| mean_dL_CB_lt0 | False |
| mean_dPSNR_ge_m005 | True |
| sign_test | False |

Sign test (per-view ΔLPIPS C − A, garden + room, 63 views): C better 23, worse 40, p = 0.043

## Held-out scores per scene (bicycle supplied the diagnostic; garden and room are new)

| scene | arm | PSNR | LPIPS | MAE edge | MAE off-edge |
|---|---|---|---|---|---|
| bicycle | A (official) | 20.1885 | 0.45574 | 0.11846 | 0.06338 |
| bicycle | B (sharpness) | 20.2020 | 0.45543 | 0.11829 | 0.06331 |
| bicycle | C (damage) | 20.1984 | 0.45547 | 0.11831 | 0.06335 |
| bicycle | Calpha (opacity-only) | 20.1981 | 0.45564 | 0.11830 | 0.06336 |
| garden | A (official) | 21.2048 | 0.40298 | 0.09982 | 0.05744 |
| garden | B (sharpness) | 21.1975 | 0.40310 | 0.10000 | 0.05742 |
| garden | C (damage) | 21.2025 | 0.40314 | 0.09996 | 0.05736 |
| garden | Calpha (opacity-only) | 21.2032 | 0.40311 | 0.09995 | 0.05735 |
| room | A (official) | 26.2217 | 0.37605 | 0.06057 | 0.02791 |
| room | B (sharpness) | 26.2001 | 0.37640 | 0.06061 | 0.02800 |
| room | C (damage) | 26.1997 | 0.37645 | 0.06065 | 0.02793 |
| room | Calpha (opacity-only) | 26.1825 | 0.37654 | 0.06074 | 0.02797 |

## Paired differences (ΔLPIPS: negative favours the first arm; ΔPSNR: POSITIVE favours the first arm; ΔMAE: negative favours the first arm)

| comparison | scene | ΔLPIPS | ΔPSNR (dB) | ΔMAE edge | ΔMAE off-edge |
|---|---|---|---|---|---|
| C − official | bicycle | -0.00028 | +0.0099 | -0.00016 | -0.00003 |
| C − official | garden | +0.00016 | -0.0023 | +0.00015 | -0.00008 |
| C − official | room | +0.00039 | -0.0219 | +0.00008 | +0.00002 |
| C − official | mean | +0.00009 | -0.0048 | +0.00002 | -0.00003 |
| C − B | bicycle | +0.00004 | -0.0037 | +0.00002 | +0.00004 |
| C − B | garden | +0.00004 | +0.0050 | -0.00004 | -0.00006 |
| C − B | room | +0.00005 | -0.0004 | +0.00004 | -0.00007 |
| C − B | mean | +0.00004 | +0.0003 | +0.00001 | -0.00003 |
| Calpha − official | bicycle | -0.00011 | +0.0096 | -0.00016 | -0.00003 |
| Calpha − official | garden | +0.00013 | -0.0016 | +0.00013 | -0.00009 |
| Calpha − official | room | +0.00049 | -0.0391 | +0.00017 | +0.00006 |
| Calpha − official | mean | +0.00017 | -0.0104 | +0.00005 | -0.00002 |
| B − official | bicycle | -0.00032 | +0.0135 | -0.00017 | -0.00007 |
| B − official | garden | +0.00012 | -0.0073 | +0.00019 | -0.00002 |
| B − official | room | +0.00035 | -0.0215 | +0.00004 | +0.00009 |
| B − official | mean | +0.00005 | -0.0051 | +0.00002 | +0.00000 |

## Encoder (CPU NanoGS + GPU scoring; arms run one after another)

| scene/arm | wall s | wall s excl. bookkeeping | scoring s | peak RSS GB | peak GPU GB | load avg (1/5/15 min) | changed merges by round |
|---|---|---|---|---|---|---|---|
| bicycle/official | 156 | 156 | 0 | 5.7 | 0.0 | 9.5, 11.5, 16.2 | —, —, — |
| bicycle/B | 413 | 386 | 64 | 8.0 | 1.9 | 8.8, 9.7, 13.7 | 3.2%, 2.9%, 2.7% |
| bicycle/C | 413 | 385 | 64 | 8.0 | 1.9 | 10.5, 9.8, 12.2 | 3.2%, 2.8%, 2.8% |
| bicycle/Calpha | 471 | 443 | 119 | 8.0 | 1.9 | 10.3, 10.8, 11.8 | 3.2%, 2.8%, 2.8% |
| garden/official | 155 | 155 | 0 | 5.4 | 0.0 | 10.6, 10.7, 11.6 | —, —, — |
| garden/B | 447 | 421 | 119 | 7.6 | 1.9 | 10.0, 10.3, 11.0 | 3.4%, 3.0%, 2.7% |
| garden/C | 450 | 423 | 123 | 7.6 | 1.9 | 11.2, 10.7, 10.9 | 3.4%, 3.0%, 2.7% |
| garden/Calpha | 454 | 428 | 119 | 7.6 | 1.9 | 10.6, 10.3, 10.6 | 3.4%, 3.0%, 2.7% |
| room/official | 41 | 41 | 0 | 1.8 | 0.0 | 11.5, 10.6, 10.7 | —, —, — |
| room/B | 106 | 100 | 37 | 2.8 | 1.9 | 10.3, 10.4, 10.6 | 3.4%, 3.0%, 2.7% |
| room/C | 106 | 100 | 36 | 2.8 | 1.9 | 10.3, 10.4, 10.6 | 3.4%, 3.0%, 3.0% |
| room/Calpha | 106 | 100 | 37 | 2.8 | 1.9 | 10.5, 10.4, 10.6 | 3.4%, 3.0%, 2.9% |

Host: {'cpu': 'x86_64', 'nproc': 24, 'loadavg_end': [9.48828125, 11.4892578125, 16.20361328125], 'gpu': 'NVIDIA RTX 6000 Ada Generation'}

File checks (count = K, identical layout, float32, bytes equal official, finite) all pass: True. Official arm byte-identical to Stage 1: {'bicycle': True, 'garden': True, 'room': True}.
