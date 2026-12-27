# Reproduce (from compress_stage1/)
    source env.sh
    python s11/check.py        # writer/reload mapping vs official I/O, GPU G vs S10
    bash s11/run.sh            # nine decodes (one process each), then evaluation and figures per scene
    python s11/report.py       # per_view.csv, per_scene.csv
One decode: python s11/decode.py <10% ply> <K25> <longest|real|cost> <out.ply>
Heavy data: /media/kavinder/hdd3/RAM/compress_stage1/backward/ (decoded PLYs, logs, full-resolution figures).
