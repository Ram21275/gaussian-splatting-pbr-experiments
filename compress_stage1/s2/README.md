# Stage 2 code (2026-12-12). Smoke test passed (`smoke_results/report.txt`); development grid (`run_dev.sh`) started. `run_final.sh` stays paused (needs `--go`).

Protocol: `../protocol_stage2.md` (frozen, committed before the code). Environment: `. ../env.sh` (GAINS conda env read-only, official 3DGS rasterizer in `../pkgs`).

## Order
1. `s2/run_dev.sh`, development only, in tmux:
   - `prep.py <dev scene> --target` for bicycle, garden and room;
   - the 48-job leave-one-scene-out grid (`grid.py loso`): `train.py` → `predict.py` on the left-out dev scene → `eval2.py`;
   - `choose.py` → `runs2/selected.json`.
2. **Review `runs2/selected.json`.**
3. `s2/run_final.sh --go` (refuses to start without the flag; also requires DEVDONE and selected.json):
   - `fetch2.sh` (held-out data is first downloaded here);
   - 4 final trainings on all dev scenes;
   - per held-out scene: Stage 1 `s1.py base/merge 0.1/refine 0.1/eval 0.1`, then `prep.py`, then `predict.py` for each final model, then `eval2.py`;
   - `report2.py`.

Status lines go to `$S2_ROOT/status` (default `runs2/status`). Per-step logs are `$S2_ROOT/logs/s2_*.log`. Launchers stop at the first failure with a non-zero exit and a FAIL line. `S2_ROOT=runs2/smoke` is used by `smoke.sh`.

## Resume behaviour
- **train.py:** saves `ckpt.pt` every 1,000 steps by atomic replace. The checkpoint holds the model, Adam, the cosine scheduler, the step count, elapsed time, the loss log, and every RNG state (torch CPU/CUDA, the two sampling generators, numpy, python). A restart resumes from it, and refuses if the config differs. Finished runs (`done.json`) are skipped.
- **prep / predict / eval2:** skip outputs that already exist and write atomically (`.tmp` then rename). A killed queue can simply be restarted.
- **Stage 1 refinement** (`s1.py refine`, used for the held-out baselines): resumes only at the job level. An interrupted refinement restarts from step 0, which takes 1–3 min, is deterministic with seed 0, and keeps its timing clean.

## Points worth checking
- **Row correspondence A ↔ B** (B was written by the official GaussianModel loaded from A). `prep.py` asserts a small median shift.
- **Residual encoding** (`common.encode_residual` / `decode_residual`): the position goes into A's local frame and is divided by A's mean scale. Decode is the exact inverse when A's rotation and scale are unchanged, which holds because the residual is applied to A.
- **The protocol leaves two choices open; these are my choices:**
  - The mass weight is clipped at its 99th percentile before normalising to mean 1; volume is heavy-tailed.
  - The context encoder runs once per splat and is reused across the iterative / flow steps. "NFE" counts trunk evaluations.
- **Flow:** one model, sampled with 1, 2 and 4 Euler steps from the same noise draw (seed 0). Training samples t ~ U(0, 1).
- **End-to-end time (`report2.py`):**
  - learned: NanoGS merge + load dense and A + KD-tree search + model load + inference + export;
  - refinement: merge + dense training-view rendering + updates + export.

  Refinement's scene/photo loading is not counted.
- `s1.py` changed only by adding timing fields (`dense_render_s`, `export_s`). `s1.py.bak_stage1` is the Stage 1 version.
- **Held-out dense check:** uses the 3DGS paper values in `report2.py` (`PAPER`, from arXiv 2308.04079 Tables 5, 6, 8 and 9).
