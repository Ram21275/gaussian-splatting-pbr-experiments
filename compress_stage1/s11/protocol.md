# Backward-NanoGS full-scene rollout (10% PLY -> exact 25% PLY): protocol

Written before any decoded output is viewed or scored. Source: the user's plan of 2026-12-24. Starts from
`inverse-split-pilot` 6306eda, branch `backward-rollout`. This is a **new end-to-end experiment**; S10's STOP stands.
Scenes bicycle, garden, room, all reported. No training, no richer candidate bank.

- **Decoder** (`decode.py`): arguments are the official 10% PLY, the integer K25, the selector and the output path. K25 is read
  from the header of the official 25% PLY by the launcher. The decoder reads no other asset, camera, photograph or trace.
- **Split:** S10's equations (`s10/invsplit.py`), r = 0.65, same 16-axis bank, seed 20261224.
- **Schedule** (identical for all selectors): batch 1 splits every root; children of root i are rows 2i, 2i+1. Batch 2 splits
  both children of q = (K25 - 2 K10) // 2 seeded roots, plus the first child of one further root if the remainder is odd.
  Children replace their parent in the live scene; batch 2 splits the batch-1 children and uses a neighbour index rebuilt on
  the updated scene.
- **Live values:** after each batch the children are put through the exact activated -> stored -> activated mapping of the
  official PLY writer and reader, so selectors see what a reload would give.
- **Selectors:** longest = bank axis 1; cost = lowest official `full_cost_pairs` (1 sample, seed 0; ties by bank index);
  real = highest overlap score G over the 16 nearest other centres. The GPU closed-form G is checked against S10's `overlap`.
- **Writer:** a vectorised PLY writer, checked byte-for-byte against the official `store_ply`. Decode time is end to end
  (PLY read to PLY written), one fresh process per scene and selector.
- **Counts logged:** K10, after batch 1, after batch 2, and after reloading the saved file.
- **Evaluation:** all held-out test views, official renderer, same resolution and black background for every column: input 10%,
  three generated 25%, direct 25%, dense. PSNR, SSIM, LPIPS-VGG against photographs; separately the same against direct-25%
  renders. Gap recovered = (PSNR_gen - PSNR_10) / (PSNR_25 - PSNR_10), only when direct 25% is above input 10%; sign kept.
- **Figures:** cameras = the two test positions and four crop windows fixed in Stage 1 from photographs only
  (`runs/<scene>/crops.json`; positions 0 and len//2). Main figure columns: photo, dense, direct 25%, generated 25% (real
  neighbours), input 10%, with counts; detail strip below at identical crops. Error maps and other selectors separately.
