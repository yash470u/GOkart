"""End-to-end API verification against the populated GOkart SQLite DB and trained checkpoints."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "backend"))

from fastapi.testclient import TestClient
from app.main import app


def main() -> None:
    c = TestClient(app)
    assert c.get("/health").status_code == 200

    ov = c.get("/api/analytics/overview").json()
    assert ov["counts"]["datasets"] >= 1
    assert ov["counts"]["skus"] == 81
    assert ov["counts"]["completed_runs"] == 13
    assert ov["counts"]["checkpoints"] == 65

    cks = c.get("/api/runs/checkpoints/all").json()
    seq_ck = next(x["id"] for x in cks if x["run_name"].endswith("seq_ft") and x["stage_idx"] == 5)
    ewc_ck = next(x["id"] for x in cks if x["run_name"].endswith("ewc_sep_lam1000") and x["stage_idx"] == 5)
    ic_ck = next(x["id"] for x in cks if x["run_name"].endswith("icarl_b200") and x["stage_idx"] == 5)

    s1 = ROOT_DIR / "storage" / "demo_samples" / "stage_1_Pink-Lady_001.jpg"
    s5 = ROOT_DIR / "storage" / "demo_samples" / "stage_5_Galia-Melon_001.jpg"

    r1 = c.post(
        "/api/predict",
        files={"file": (s1.name, s1.read_bytes(), "image/jpeg")},
        data={"checkpoint_id": ewc_ck, "compare_checkpoint_id": seq_ck},
    )
    assert r1.status_code == 200
    r1_json = r1.json()

    r5 = c.post(
        "/api/predict",
        files={"file": (s5.name, s5.read_bytes(), "image/jpeg")},
        data={"checkpoint_id": ic_ck, "compare_checkpoint_id": seq_ck},
    )
    assert r5.status_code == 200
    r5_json = r5.json()

    crops = c.post(
        "/api/predict/scene-crops",
        files={"file": (s5.name, s5.read_bytes(), "image/jpeg")},
        data={"checkpoint_id": ewc_ck},
    )
    assert crops.status_code == 200
    crops_json = crops.json()
    assert crops_json["num_crops"] == 5

    csv_res = c.get("/api/analytics/export/csv")
    assert csv_res.status_code == 200
    assert len(csv_res.text.splitlines()) == 14  # header + 13 runs

    cm_res = c.get(f"/api/analytics/confusion/{cks[0]['run_id']}/5")
    assert cm_res.status_code == 200
    assert len(cm_res.json()["classes"]) == 81

    print(
        "Stage1 Pink-Lady -> EWC1000:",
        r1_json["primary"]["raw_top1_label"],
        round(r1_json["primary"]["confidence"], 3),
        "| SeqFT:",
        r1_json["comparison"]["raw_top1_label"],
        round(r1_json["comparison"]["confidence"], 3),
    )
    print(
        "Stage5 Galia-Melon -> iCaRL:",
        r5_json["primary"]["raw_top1_label"],
        round(r5_json["primary"]["confidence"], 3),
        "| SeqFT:",
        r5_json["comparison"]["raw_top1_label"],
        round(r5_json["comparison"]["confidence"], 3),
    )
    print("Crops:", crops_json["num_crops"], "CSV lines:", len(csv_res.text.splitlines()), "CM classes:", len(cm_res.json()["classes"]))
    print("[OK] End-to-end API checks passed.")


if __name__ == "__main__":
    main()
