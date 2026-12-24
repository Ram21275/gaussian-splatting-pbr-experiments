# Reproduce (from compress_stage1/, after `source env.sh`)
    python s10/local.py bicycle smoke                      # 12-parent smoke run
    for s in bicycle garden room; do python s10/local.py $s full; done
    python s10/analyze.py                                  # CSVs, decision rules, crops
    python s10/make_crops.py                               # crops only
    python s10/posthoc.py                                  # post-hoc breakdown (not part of the decision)
Heavy data: /media/kavinder/hdd3/RAM/compress_stage1/invsplit/ (full.json per scene, candidate PLYs, logs).
Seed 20261224. Asset and protocol hashes: assets.sha256.
