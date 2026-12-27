# Backward-NanoGS full-scene rollout, 10% -> exact 25%: the decode makes photographs worse

2026-12-24. New end-to-end experiment from `inverse-split-pilot` 6306eda; S10's STOP decision is unchanged. Protocol:
`protocol.md`. Frozen r = 0.65, S10 split equations and 16-axis bank, two accumulating batches.

**On all three scenes, every selector's generated 25% scores below its own 10% input in PSNR, SSIM and LPIPS.**

## Did generated 25% improve on its input, and how far is it from direct 25%?
Real-neighbour selector, held-out means.
| | bicycle | garden | room |
|---|---|---|---|
| PSNR input 10% / generated / direct 25% | 20.19 / 19.82 / 22.10 | 21.20 / 20.77 / 23.33 | 26.22 / 25.50 / 28.41 |
| generated minus input (dB) | **-0.37** | **-0.44** | **-0.72** |
| generated minus direct 25% (dB) | -2.28 | -2.56 | -2.90 |
| fraction of the input-to-direct gap recovered | **-0.19** | **-0.21** | **-0.33** |
| LPIPS input / generated / direct (lower is better) | .456 / .469 / .346 | .403 / .422 / .280 | .376 / .386 / .307 |
| held-out views with higher PSNR than input | 0 of 25 | 0 of 24 | 2 of 39 |

## All selectors (PSNR / SSIM / LPIPS; gap recovered)
| model | bicycle | garden | room |
|---|---|---|---|
| input 10% | 20.19 / .458 / .456 | 21.20 / .501 / .403 | 26.22 / .802 / .376 |
| longest axis | 19.93 / .449 / .465; -0.14 | 20.61 / .481 / .420; -0.28 | 25.48 / .792 / .385; -0.34 |
| official cost | 19.89 / .447 / .468; -0.16 | 20.68 / .481 / .422; -0.25 | 25.45 / .791 / .385; -0.35 |
| real neighbours | 19.82 / .445 / .469; -0.19 | 20.77 / .482 / .422; -0.21 | 25.50 / .791 / .386; -0.33 |
| direct 25% | 22.10 / .600 / .346 | 23.33 / .669 / .280 | 28.41 / .853 / .307 |
| dense | 25.20 / .764 / .212 | 27.32 / .866 / .109 | 31.39 / .919 / .223 |

No selector is best on all scenes; on each scene they are within 0.15 dB of each other.

## Agreement with direct-25% renders (PSNR dB; not against photographs)
| | bicycle | garden | room |
|---|---|---|---|
| input 10% | 24.19 | 24.83 | 30.69 |
| generated, real neighbours | 23.25 | 23.83 | 28.97 |

The generated scenes are also further from direct 25% than their inputs are.

## Counts (identical for all selectors)
| scene | K10 | after batch 1 | after batch 2 | after reload |
|---|---|---|---|---|
| bicycle | 613,195 | 1,226,390 | 1,532,988 | 1,532,988 |
| garden | 583,478 | 1,166,956 | 1,458,696 | 1,458,696 |
| room | 159,338 | 318,676 | 398,344 | 398,344 |

## Cost
| | bicycle | garden | room |
|---|---|---|---|
| input / decoded PLY (MB) | 152 / 380 | 145 / 362 | 40 / 99 |
| decode seconds: longest / real / cost | 3.4 / 10.1 / 38.7 | 3.2 / 9.8 / 37.5 | 0.9 / 3.0 / 10.2 |
| peak RAM, real (GB); peak GPU (GB) | 2.2; 0.15 | 2.1; 0.15 | 1.4; 0.08 |
Longest and cost run on the CPU; real neighbours uses the GPU. The machine was shared.

## Figures
Columns: photograph, dense, direct 25%, generated 25% (real neighbours), input 10%. Cameras and crops were fixed in Stage 1
from the photographs. Full resolution: `/media/kavinder/hdd3/RAM/compress_stage1/backward/figures/`.

![bicycle](results/main_bicycle__DSC8679.png)
![bicycle 2](results/main_bicycle__DSC8776.png)
![garden](results/main_garden_DSC07956.png)
![garden 2](results/main_garden_DSC08052.png)
![room](results/main_room_DSCF4667.png)
![room 2](results/main_room_DSCF4819.png)

Separate: `results/selectors_*.png` (all three selectors) and `results/error_*.png` (|render - photo|, x4).
In the garden hedge crop, the longest-axis and official-cost decodes show dark patches that the input does not have.

## What this does and does not show
- This fixed, symmetric, equal-colour split with these three selectors does not restore detail at 25%.
- It does not test other r values, unequal children or a learned generator, and does not say why the splits hurt.

Data: `results/per_view.csv`, `results/per_scene.csv`, `results/decode_*.json`, `results/check.json`, `commands.md`.
