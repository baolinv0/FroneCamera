"""Release checks use temporary, non-human fixtures. No private photos in CI."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from qwen_tmqa.portrait import measure_photo

from portrait_eval.front_v1 import create_app, load, main
from portrait_eval.v1_verify import verify_run


@pytest.fixture
def project(tmp_path: Path):
    for device, color in [("Camera-X", 125), ("Camera-Z", 210)]:
        folder = tmp_path / "input" / device
        folder.mkdir(parents=True)
        for number in (1, 2):
            Image.new("RGB", (80, 100), (color, 110, 45)).save(folder / f"{number}.png")
    out = tmp_path / "run"
    main(["evaluate", "--root", str(tmp_path / "input"), "--out", str(out)])
    return out


def boxes(client, side=0):
    current = client.get("/api/run").json()["scenes"][0]
    return {
        "scene": "S01",
        "asset_id": current["slots"][side]["asset_id"],
        "revision": current["revision"],
        "faces": [{"id": "P1", "bbox": [5, 10, 60, 70]}],
    }


def test_no_reviews_no_annotations_and_reproducibility(project):
    verified = verify_run(project)
    assert verified["FrontCamera"]["checklist"] == 20
    assert verified["FrontCamera"]["face_pairs"] == 0
    assert verified["validation"]["status"] == "not_measured"
    assert verified["validation"]["agreement"] is None
    assert verified["IQA"]["source_hashes"] == 4
    assert (project / "report.html").stat().st_size > 1000
    run = load(project / "run.json")
    first = run["scenes"][0]["slots"][0]
    independent = measure_photo(
        project.parent / "input" / "Camera-X" / "1.png", [], project.parent / "other"
    )
    assert independent["whole"] == first["whole"]
    with pytest.raises(ValueError, match="新目录"):
        main(["evaluate", "--root", str(project.parent / "input"), "--out", str(project)])
    (project / "report.html").write_text("old")
    with pytest.raises(ValueError, match="stale report"):
        verify_run(project)


def test_anonymous_then_correct_review_and_invalidate_on_edit(project):
    client = TestClient(create_app(project))
    assert client.get("/").status_code == 200
    assert client.get("/sources.json").status_code == 404
    assert client.get("/media/test/missing.jpg").status_code == 404
    first = boxes(client)
    assert client.post("/api/boxes", json=first).status_code == 200
    assert client.post("/api/boxes", json=first).status_code == 409
    second = boxes(client, 1)
    updated = client.post("/api/boxes", json=second).json()
    assert updated["scenes"][0]["analysis"]["comparisons"][0]["delta_y"] > 0
    anonymous = client.get("/api/blind")
    for secret in ("Camera-X", "Camera-Z", "sha256", "asset_id", "/media/", "analysis", "metrics"):
        assert secret not in anonymous.text
    s = anonymous.json()["scenes"][0]
    assert client.get("/" + s["slots"][0]["preview"]).status_code == 200
    payload = {
        "scene": "S01",
        "person": "P1",
        "dimension": "d01",
        "reviewer": "qa",
        "revision": s["revision"],
    }
    vote = {**payload, "left": "A", "right": "B", "vote": "right"}
    assert (
        client.post(
            "/api/blind", json=vote, headers={"Origin": "https://another.invalid"}
        ).status_code
        == 403
    )
    assert client.post("/api/blind", json=vote).json() == {"saved": True}
    assert client.post("/api/blind", json=vote).status_code == 400
    review = {**payload, "left": "Camera-X", "right": "Camera-Z", "decision": "corrected"}
    assert client.post("/api/review", json=review).status_code == 400
    for value in ("accepted", "rejected", "insufficient", "corrected"):
        r = client.post(
            "/api/review",
            json={**review, "decision": value, "note": "qa-judgment<script>bad()</script>"},
        )
        assert r.status_code == 200 and r.json()["reviews"][0]["decision"] == value
        assert "history" not in r.json()
    restarted = TestClient(create_app(project))
    assert "qa-judgment&lt;script&gt;" in restarted.get("/report").text
    assert restarted.get("/api/run").json()["validation"]["eligible"] == 1
    assert restarted.post("/api/blind", json={**vote, "dimension": "d02"}).status_code == 400
    invalid = boxes(client)
    invalid["faces"][0]["bbox"][0] = -1
    assert client.post("/api/boxes", json=invalid).status_code == 400
    clean = client.post("/api/boxes", json={**boxes(client), "faces": []}).json()
    assert clean["validation"]["agreement"] is None
    assert not clean["reviews"] and not clean["votes"]
    assert "qa-judgment" not in restarted.get("/report").text
    assert load(project / "run.json")["history"][-1]["reviews"][0]["decision"] == "corrected"
    verify_run(project)


def test_swap_removes_scene_local_identity_and_checks_both_versions(project):
    c = TestClient(create_app(project))
    for side in [0, 1]:
        assert c.post("/api/boxes", json=boxes(c, side)).status_code == 200
    s, t = c.get("/api/run").json()["scenes"]
    swap = {
        "scene": s["id"],
        "other": t["id"],
        "device": "Camera-X",
        "revision": s["revision"],
        "other_revision": t["revision"],
    }
    assert c.post("/api/swap", json={**swap, "other_revision": "old"}).status_code == 409
    r = c.post("/api/swap", json=swap)
    assert r.status_code == 200
    a, b = r.json()["scenes"]
    assert not a["analysis"]["comparisons"] and not b["analysis"]["comparisons"]
    assert b["slots"][0]["faces"][0]["id"] == "U1"
    assert b["slots"][0]["asset_id"] == s["slots"][0]["asset_id"]
    verify_run(project)


def test_changed_input_is_not_accepted_for_new_measurement(project):
    c = TestClient(create_app(project))
    before = load(project / "run.json")
    (project.parent / "input" / "Camera-X" / "1.png").write_bytes(b"changed")
    assert c.post("/api/boxes", json=boxes(c)).status_code == 400
    assert json.loads((project / "run.json").read_text(encoding="utf-8")) == before
    with pytest.raises(ValueError, match="changed input"):
        verify_run(project)


def test_reveal_closes_later_votes_across_restart_and_roi_revision(project):
    c = TestClient(create_app(project))
    revision = boxes(c)["revision"]
    who = {"scene": "S01", "revision": revision, "reviewer": "R"}
    vote = {**who, "left": "A", "right": "B", "person": "scene", "dimension": "d02", "vote": "tie"}
    assert c.post("/api/reveal", json=who).status_code == 400
    assert c.post("/api/blind", json=vote).status_code == 200
    assert c.post("/api/reveal", json=who).status_code == 200
    c = TestClient(create_app(project))
    assert c.post("/api/blind", json={**vote, "dimension": "d10"}).status_code == 400
    assert c.post("/api/boxes", json=boxes(c)).status_code == 200
    vote["revision"] = boxes(c)["revision"]
    assert c.post("/api/blind", json=vote).status_code == 400
    assert c.post("/api/blind", json={**vote, "reviewer": "new"}).status_code == 200


def test_portable_project_can_reattach_source_folder(project):
    config = load(project / "sources.json")
    source = Path(config["root"])
    config["root"] = "../offline"
    (project / "sources.json").write_text(json.dumps(config), encoding="utf-8")
    c = TestClient(create_app(project))
    assert c.get("/report").status_code == 200
    assert c.post("/api/boxes", json=boxes(c)).status_code == 400
    c = TestClient(create_app(project, source))
    assert c.post("/api/boxes", json=boxes(c)).status_code == 200
    assert verify_run(project, source)["IQA"]["native_faces"] == 1
