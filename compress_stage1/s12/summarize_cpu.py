"""Collect pre-image S12 counts, byte sizes, timing, and CPU gates."""
import json
from pathlib import Path

from rollout import OUT


def main():
    rows = []
    for scene in ("bicycle", "garden", "room"):
        for fraction in (.1, .25):
            root = OUT / scene / f"K_{fraction:g}"
            for arm in ("A_exact", "A_bytes", "B", "C"):
                meta = json.loads((root / arm / "encode.json").read_text())
                row = {key: meta[key] for key in ("scene", "arm", "fraction", "count",
                       "ply_bytes", "sidecar_bytes", "total_bytes", "encode_seconds", "peak_rss_gib")}
                if arm in ("B", "C"):
                    alignment = json.loads((root / arm / "alignment.json").read_text())
                    assert alignment["gradient_rows_aligned"] and alignment["max_abs_reload_delta"] == 0
                    row["alignment_exact"] = True
                if arm == "A_bytes":
                    row["byte_delta_from_B"] = meta["byte_delta"]
                rows.append(row)
    result = {"status": "CPU_GATES_PASS_GPU_IMAGE_EVAL_PENDING", "rows": rows}
    path = OUT / "cpu_summary.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps({"status": result["status"], "models": len(rows), "path": str(path)}))


if __name__ == "__main__":
    main()
