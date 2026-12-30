"""Aggregate held-out S12 quality JSONs without mixing analytic pilot results."""
import csv
import json

from rollout import OUT

METRICS = ("psnr", "ssim", "lpips")
FIELDS = ("scene", "fraction", "arm", "count", "ply_bytes", "sidecar_bytes",
          "total_bytes", "encode_seconds", "peak_encode_rss_gib", "render_fps",
          "peak_render_gpu_gib", "psnr", "ssim", "lpips")


def main():
    summaries, views, deltas = [], [], []
    for scene in ("bicycle", "garden", "room"):
        for fraction in (.1, .25):
            root = OUT / scene / f"K_{fraction:g}"
            result = json.loads((root / "quality.json").read_text())
            gate = json.loads((root / "zero_gradient.json").read_text())
            assert result["scene"] == scene and result["fraction"] == fraction
            assert len(gate["zero_gradient"]) == len(result["split"]["test"])
            assert all(x["bitwise"] for x in gate["zero_gradient"])
            arms = result["arms"]
            assert set(arms) == {"A", "A_bytes", "B", "C"}
            assert arms["A"]["count"] == arms["B"]["count"] == arms["C"]["count"]
            assert [x["camera"] for x in gate["zero_gradient"]] == result["split"]["test"]
            for arm in ("A", "A_bytes", "B", "C"):
                record = arms[arm]
                assert [x["camera"] for x in record["per_view"]] == result["split"]["test"]
                assert record["ply_bytes"] + record["sidecar_bytes"] == record["total_bytes"]
                summaries.append({key: (scene if key == "scene" else fraction if key == "fraction"
                                  else arm if key == "arm" else record[key]) for key in FIELDS})
                for view in record["per_view"]:
                    views.append(dict(scene=scene, fraction=fraction, arm=arm, **view))
            delta = dict(scene=scene, fraction=fraction)
            for metric in METRICS:
                delta[f"B_minus_A_{metric}"] = arms["B"][metric] - arms["A"][metric]
                delta[f"C_minus_B_{metric}"] = arms["C"][metric] - arms["B"][metric]
                delta[f"B_minus_A_bytes_{metric}"] = arms["B"][metric] - arms["A_bytes"][metric]
            delta["A_bytes_minus_B_total_bytes"] = arms["A_bytes"]["total_bytes"] - arms["B"]["total_bytes"]
            deltas.append(delta)
    for name, rows in (("quality_summary.csv", summaries), ("per_view.csv", views), ("quality_deltas.csv", deltas)):
        with (OUT / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(dict(settings=len(deltas), arm_rows=len(summaries), per_view_rows=len(views),
                          deltas=deltas), indent=2))


if __name__ == "__main__":
    main()
