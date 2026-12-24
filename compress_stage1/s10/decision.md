# Inverse-NanoGS split pilot: STOP at the local diagnostic (headroom fails)

2026-12-24. Bicycle, Garden, Room; 128 merged parents each; reserved scenes untouched. Protocol: `protocol.md`.

**The symmetric, equal-colour candidate family (r = 0.65, 16 axes) is too limited under this test.** Even the oracle split is
further from the true-child render than leaving the parent unsplit.

## Four questions
1. **Did valid inverse splits exist in the official implementation?** Yes, with a limit. All children are positive-definite,
   child order makes no difference, and the official forward merge of the reloaded pair recovers the parent: relative covariance
   error median about 1e-5, maximum 9e-4; alpha within 6e-8. For very small parents the merger's 1e-8 jitter breaks this (a
   synthetic parent with scales about 1e-4 came back 42% off); 5-9% of sampled parents have jitter above 1% of their smallest
   variance. 50-59% of parents are fully opaque, so their children have alpha about 0.999.
2. **Did the bank contain visually useful alternatives?** Not in aggregate. Some split beats the unsplit parent for 42-51% of
   parents, but summed oracle error is above the unsplit error on all three scenes. The differences are a few pixels each.
3. **Did true neighbours select them?** No. The neighbour rule fails too. The real-neighbour choice is the oracle's for 5-11%
   of parents (chance 6%).
4. **Did that improve held-out photographs at 25%?** Unrun.

## Phases
| phase | status |
|---|---|
| A split and smoke tests | run |
| B five selectors | run (on the sampled parents) |
| C local diagnostic | run; both rules fail |
| D exact 10% -> 25% decoder, held-out PSNR/SSIM/LPIPS, bytes, decoder time, memory, counts | **unrun** |

## Summed E relative to the unsplit parent (lower is better; 1.00 = do not split)
| | oracle | longest axis | official cost | real neighbours | rotated (3 seeds) | random | headroom | rule |
|---|---|---|---|---|---|---|---|---|
| bicycle | 1.45 | 2.02 | 2.11 | 2.08 | 1.71 | 2.05 | -45% | fail |
| garden | 1.19 | 1.56 | 1.65 | 1.56 | 1.60 | 1.66 | -19% | fail |
| room | 1.49 | 1.83 | 4.62 | 2.47 | 5.50 | 4.86 | -49% | fail |

Paired oracle minus unsplit, as a share of the unsplit sum, 95% interval over spatial blocks: bicycle 0.45 [0.07, 0.96],
garden 0.19 [-0.07, 0.49], room 0.49 [-0.18, 1.32]. Only bicycle's excludes zero. The sums are heavy-tailed: five parents carry
55-67% of the oracle's sum. The median per-parent oracle/unsplit ratio is 1.22, 1.05, 0.98.

Neighbour rule: the real-neighbour score beats all three controls only on garden, where it recovers 2% of the longest-to-oracle
gap (20% required). Gradient-image error gives the same ordering of oracle against unsplit (1.37, 1.11, 1.42).

## Selector notes
- **Official cost is close to noise here.** Its choice with 1 sample matches the 4096-sample choice for 12-14% of parents (chance
  6%), and no parent had a near-tie at 1e-3, so the 1-sample differences look decisive but are not.
- **Overlap score:** batched and scalar references agree to 9e-13. A single neighbour almost never dominates the score.
  Whether its misses come from duplicating a nearby surface or filling a gap was **not classified**: at one splat per edit the
  images do not show it.

## Images
Each example has the renders and, below, the amplified |render - true-child render|. Per scene: oracle helps but neighbours
miss, largest regressions, median parents. The protocol also asked for thin structures, gaps and flat surfaces in the 25%
decode; that phase is unrun, so those fixed crops do not exist.

![bicycle](results/crops_bicycle.png)
![garden](results/crops_garden.png)
![room](results/crops_room.png)

## Post-hoc (written after the results; changes no decision)
- With hidden information to choose between the best split and no split per parent, the summed error would fall by 8%
  (bicycle), 11% (garden) and 26% (room). So some parents do benefit; a selector would also have to know when not to split.
- Saturated opacity does not explain the failure: the oracle also loses on unsaturated parents.
- A likely but untested reason: true children differ from each other in colour, opacity and size, which this family cannot express.

Files: `results/per_parent.csv`, `results/per_scene.csv` (with seconds per scene), `results/local_summary.json`,
`results/synthetic.json`, `results/posthoc.json`, `commands.md`, `assets.sha256`.
