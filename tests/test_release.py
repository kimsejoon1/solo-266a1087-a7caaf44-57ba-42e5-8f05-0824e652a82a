"""Tests for the fixed-URL release/publishing workflow.

The deployment side always downloads from the same ``/release`` URL.  A
maintainer publishes an accepted round, but the switch only happens while that
round is still the training best.  These tests cover the gating, the atomic
switch, in-flight download safety, the one-extra-weight retention bound,
reclamation of eliminated weights, and restart durability.
"""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def make_client(tmp_path: Path, **kwargs) -> TestClient:
    settings = Settings(data_dir=tmp_path / "data", **kwargs)
    return TestClient(create_app(settings))


def restart(client: TestClient, tmp_path: Path, **kwargs) -> TestClient:
    settings = Settings(**{"data_dir": tmp_path / "data", **kwargs})
    return TestClient(create_app(settings))


def submit(client: TestClient, round_number: int, content: bytes) -> object:
    return client.post(
        "/weights",
        data={"round": str(round_number)},
        files={"file": (f"w{round_number}.bin", io.BytesIO(content))},
    )


def report(client: TestClient, round_number: int, loss: float) -> object:
    return client.post("/loss", json={"round": round_number, "loss": loss})


def publish(client: TestClient, round_number: int) -> object:
    return client.post("/releases", json={"round": round_number})


def release_files(tmp_path: Path) -> list[Path]:
    directory = tmp_path / "data" / "releases"
    return sorted(path for path in directory.iterdir() if not path.name.startswith("."))


def drive_to_best(client: TestClient) -> None:
    """Round 1 judged and best, with no release yet."""
    submit(client, 1, b"round-one")
    report(client, 1, 0.9)


# ------------------------------------------------------------- before release


def test_release_404_until_published(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    drive_to_best(client)

    response = client.get("/release")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "no_release"

    info = client.get("/releases").json()
    assert info == {"published": False, "release": None, "best_round": 1}
    assert client.get("/status").json()["release"] is None


def test_publish_requires_a_decided_round(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, b"round-one")  # pending, not judged

    response = publish(client, 1)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "round_not_decided"
    assert client.get("/release").status_code == 404


def test_publish_rejects_a_round_that_is_not_the_best(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, b"r1")
    submit(client, 2, b"r2")
    report(client, 1, 0.9)
    report(client, 2, 0.8)  # round 2 is the best

    response = publish(client, 1)
    assert response.status_code == 409
    body = response.json()["error"]
    assert body["code"] == "release_round_not_best"
    assert body["best_round"] == 2
    assert client.get("/release").status_code == 404


def test_publish_validates_round_input(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    drive_to_best(client)

    assert client.post("/releases", json={"round": 0}).status_code == 422
    assert client.post("/releases", json={}).status_code == 422
    assert client.post(
        "/releases", data={"round": "nope"}
    ).status_code == 422
    # A JSON boolean must not be coerced into round 1.
    assert client.post(
        "/releases", json={"round": True}
    ).status_code == 422
    assert client.get("/release").status_code == 404


# ----------------------------------------------------------------- happy path


def test_publish_serves_weight_from_fixed_url_with_round_headers(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    drive_to_best(client)

    response = publish(client, 1)
    assert response.status_code == 200
    body = response.json()
    assert body["accepted"] is True
    assert body["switched"] is True
    assert body["round"] == 1
    assert body["release"]["round"] == 1
    assert body["release"]["download_url"] == "/release"

    released = client.get("/release")
    assert released.status_code == 200
    assert released.content == b"round-one"
    assert released.headers["x-round"] == "1"
    assert released.headers["x-release-round"] == "1"
    assert released.headers["x-release-loss"] == "0.9"

    info = client.get("/releases").json()
    assert info["published"] is True
    assert info["release"]["round"] == 1
    assert info["release"]["loss"] == 0.9
    assert "published_at" in info["release"]
    assert client.get("/status").json()["release"]["round"] == 1


def test_publish_accepts_form_and_query(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    drive_to_best(client)

    assert client.post("/releases", data={"round": "1"}).status_code == 200
    assert client.get("/release").content == b"round-one"

    # A query-only request also works.
    fresh = make_client(tmp_path / "other", patience=10, max_pending=10)
    submit(fresh, 1, b"only")
    report(fresh, 1, 0.1)
    response = fresh.post("/releases", params={"round": 1})
    assert response.status_code == 200
    assert fresh.get("/release").content == b"only"


def test_republishing_same_round_is_idempotent_and_keeps_one_file(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    drive_to_best(client)
    publish(client, 1)

    response = publish(client, 1)
    assert response.status_code == 200
    assert response.json()["switched"] is False
    assert len(release_files(tmp_path)) == 1
    assert client.get("/release").content == b"round-one"


# ------------------------------------------------------- hard links / storage


def test_publish_hard_links_instead_of_copying_content(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    drive_to_best(client)
    publish(client, 1)

    weights = list((tmp_path / "data" / "weights").glob("round-*"))
    links = release_files(tmp_path)
    assert len(weights) == 1 and len(links) == 1
    weight_stat = weights[0].stat()
    link_stat = links[0].stat()
    # Same inode means no content was copied; the name is just a second link.
    assert weight_stat.st_ino == link_stat.st_ino
    assert weight_stat.st_dev == link_stat.st_dev
    assert link_stat.st_nlink >= 2


def test_at_most_one_extra_weight_is_retained_across_switches(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, b"r1")
    report(client, 1, 0.9)
    publish(client, 1)

    submit(client, 2, b"r2")
    report(client, 2, 0.8)  # round 2 becomes best; round 1 is eliminated
    # Training already dropped round 1's weight, but the release still serves it.
    assert client.get("/release").content == b"r1"
    assert len(release_files(tmp_path)) == 1

    publish(client, 2)
    # Exactly one release link exists: the replaced one was reclaimed.
    assert len(release_files(tmp_path)) == 1
    assert client.get("/release").content == b"r2"

    # One weight inode total (best weight + its release hard link).
    inodes = {
        path.stat().st_ino
        for path in list((tmp_path / "data" / "weights").glob("round-*"))
        + release_files(tmp_path)
    }
    assert len(inodes) == 1


def test_replaced_release_is_reclaimed_only_when_training_dropped_it(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, b"r1")
    report(client, 1, 0.9)
    publish(client, 1)
    first_link = release_files(tmp_path)[0]

    submit(client, 2, b"r2")
    report(client, 2, 0.8)
    publish(client, 2)

    # Round 1 was eliminated by training and replaced as the release: its file
    # is fully reclaimed.
    assert not first_link.exists()
    assert client.get("/release").content == b"r2"


def test_training_best_refresh_keeps_published_weight_available(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, b"r1")
    report(client, 1, 0.9)
    publish(client, 1)

    # A newer best makes training discard round 1's own weight file.
    submit(client, 2, b"r2")
    report(client, 2, 0.8)
    weight_names = [
        path.name for path in (tmp_path / "data" / "weights").glob("round-*")
    ]
    assert all(not name.startswith("round-00000001") for name in weight_names)

    # The fixed URL still serves the published round 1 bytes.
    assert client.get("/release").status_code == 200
    assert client.get("/release").content == b"r1"
    assert client.get("/releases").json()["release"]["round"] == 1


# ------------------------------------------------------------- atomic switch


def test_rejected_publish_keeps_serving_previous_release(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, b"r1")
    report(client, 1, 0.9)
    publish(client, 1)

    submit(client, 2, b"r2")
    report(client, 2, 0.8)  # best is now round 2

    # Trying to (re-)publish the stale round 1 must not change anything.
    rejected = publish(client, 1)
    assert rejected.status_code == 409
    assert rejected.json()["error"]["code"] == "release_round_not_best"
    assert client.get("/release").content == b"r1"
    assert client.get("/releases").json()["release"]["round"] == 1
    assert len(release_files(tmp_path)) == 1

    # Publishing the actual best performs the switch at the fixed URL.
    accepted = publish(client, 2)
    assert accepted.status_code == 200
    assert accepted.json()["switched"] is True
    assert client.get("/release").content == b"r2"
    assert client.get("/releases").json()["release"]["round"] == 2


def test_failed_publish_leaves_previous_release_untouched(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, b"r1")
    report(client, 1, 0.9)
    publish(client, 1)

    # Break the current best's underlying file, then promote a new best that
    # points at a missing file.  Publishing must fail without touching r1.
    submit(client, 2, b"r2")
    report(client, 2, 0.8)
    for weight in (tmp_path / "data" / "weights").glob("round-*"):
        weight.unlink()

    failed = publish(client, 2)
    assert failed.status_code == 409
    assert failed.json()["error"]["code"] == "weight_unavailable"
    assert client.get("/release").content == b"r1"
    # No staged temporary link is left behind.
    leftovers = list(
        (tmp_path / "data" / "releases").glob(".release-link-*")
    )
    assert leftovers == []


def test_started_download_reads_old_version_after_a_switch(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    store = client.app.state.store
    submit(client, 1, b"r1-old-version")
    report(client, 1, 0.9)
    publish(client, 1)

    # A deployment download starts and holds an open handle to round 1.
    in_flight = store.release_weight()
    assert in_flight.round == 1

    submit(client, 2, b"r2-new-version")
    report(client, 2, 0.8)
    publish(client, 2)

    # New downloads get the new version at the same fixed URL.
    assert client.get("/release").content == b"r2-new-version"
    # The already-started download still reads the complete old version.
    data = in_flight.file.read()
    in_flight.file.close()
    assert data == b"r1-old-version"


# ----------------------------------------------------------- stop / restart


def test_release_survives_early_stop_and_restart(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=1, max_pending=10)
    submit(client, 1, b"r1")
    report(client, 1, 0.9)
    publish(client, 1)
    submit(client, 2, b"r2")
    assert report(client, 2, 1.0).json()["stopped"] is True

    # The job stopped, but the published weight is still downloadable.
    assert client.get("/release").content == b"r1"

    restarted = restart(client, tmp_path, patience=1, max_pending=10)
    assert restarted.get("/release").status_code == 200
    assert restarted.get("/release").content == b"r1"
    info = restarted.get("/releases").json()
    assert info["published"] is True
    assert info["release"]["round"] == 1
    assert restarted.get("/status").json()["release"]["round"] == 1


def test_restart_keeps_release_when_training_eliminated_its_round(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, b"r1")
    report(client, 1, 0.9)
    publish(client, 1)
    submit(client, 2, b"r2")
    report(client, 2, 0.8)  # training drops round 1; release keeps it

    restarted = restart(client, tmp_path, patience=10, max_pending=10)
    assert restarted.get("/release").content == b"r1"
    assert restarted.get("/releases").json()["release"]["round"] == 1
    assert len(release_files(tmp_path)) == 1


def test_restart_reconciles_release_directory(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    drive_to_best(client)
    publish(client, 1)
    live_link = release_files(tmp_path)[0]

    releases_dir = tmp_path / "data" / "releases"
    (releases_dir / "round-00000099-orphan.bin").write_bytes(b"stale")
    (releases_dir / ".release-link-staged").write_bytes(b"staged")

    restarted = restart(client, tmp_path, patience=10, max_pending=10)
    assert restarted.get("/release").status_code == 200
    remaining = {path.name for path in releases_dir.iterdir()}
    assert live_link.name in remaining
    assert "round-00000099-orphan.bin" not in remaining
    assert ".release-link-staged" not in remaining


def test_publish_after_restart_switches_and_reclaims_old_link(
    tmp_path: Path,
) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, b"r1")
    report(client, 1, 0.9)
    publish(client, 1)
    old_link = release_files(tmp_path)[0]

    submit(client, 2, b"r2")
    report(client, 2, 0.8)
    restarted = restart(client, tmp_path, patience=10, max_pending=10)

    response = restarted.post("/releases", json={"round": 2})
    assert response.status_code == 200
    assert response.json()["switched"] is True
    assert not old_link.exists()
    assert len(release_files(tmp_path)) == 1
    assert restarted.get("/release").content == b"r2"


# ----------------------------------------------------------- existing rules


def test_training_and_validator_endpoints_are_unchanged(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, b"r1")
    submit(client, 2, b"r2")
    report(client, 1, 0.9)
    report(client, 2, 0.8)

    # The training best download still follows its original semantics.
    best = client.get("/best")
    assert best.status_code == 200
    assert best.content == b"r2"
    assert best.headers["x-best-round"] == "2"
    # Pending listing and order checks still behave as before.
    assert client.get("/weights").json()["weights"] == []
    assert submit(client, 1, b"dup").status_code == 409

    # And the release is independent until explicitly published.
    assert client.get("/release").status_code == 404
    publish(client, 2)
    assert client.get("/release").content == b"r2"
    assert client.get("/best").content == b"r2"


def test_release_url_is_stable_across_switches(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    for round_number, content, loss in (
        (1, b"r1", 0.9),
        (2, b"r2", 0.8),
        (3, b"r3", 0.7),
    ):
        submit(client, round_number, content)
        report(client, round_number, loss)
        publish(client, round_number)
        response = client.get("/release")
        assert response.status_code == 200
        assert response.content == content
        assert response.headers["x-release-round"] == str(round_number)
    assert len(release_files(tmp_path)) == 1


def test_no_temp_files_left_in_data_dir(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    drive_to_best(client)
    publish(client, 1)

    leftovers = []
    for directory in (
        tmp_path / "data" / "weights",
        tmp_path / "data" / "releases",
    ):
        leftovers.extend(directory.glob(".*"))
    assert leftovers == []


def test_publish_is_blocked_once_the_job_has_stopped(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=1, max_pending=10)
    submit(client, 1, b"r1")
    report(client, 1, 0.9)
    publish(client, 1)
    submit(client, 2, b"r2")
    assert report(client, 2, 1.0).json()["stopped"] is True

    # After stopping, the best (round 1) is still publishable idempotently...
    again = publish(client, 1)
    assert again.status_code == 200
    assert again.json()["switched"] is False
    # ...but a round past the stop point can never be the best and is rejected.
    response = publish(client, 2)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "release_round_not_best"
    assert client.get("/release").content == b"r1"


def test_concurrent_publish_requests_leave_one_consistent_release(
    tmp_path: Path,
) -> None:
    import threading

    client = make_client(tmp_path, patience=10, max_pending=10)
    drive_to_best(client)
    barrier = threading.Barrier(8)
    outcomes: list[int] = []

    def worker() -> None:
        barrier.wait()
        outcomes.append(publish(client, 1).status_code)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert outcomes == [200] * 8
    assert len(release_files(tmp_path)) == 1
    assert client.get("/release").content == b"round-one"


def test_old_link_is_protected_while_training_still_references_it(
    tmp_path: Path,
) -> None:
    # Drive the purge path directly: an old release path that is also still a
    # live training reference must never be unlinked by the reclamation step.
    client = make_client(tmp_path, patience=10, max_pending=10)
    store = client.app.state.store
    drive_to_best(client)
    publish(client, 1)

    weights = list((tmp_path / "data" / "weights").glob("round-*"))
    assert len(weights) == 1
    live_path = weights[0]
    # Asking the purge helper to delete the live training path is a no-op.
    store._purge([live_path])
    assert live_path.exists()
    assert client.get("/release").content == b"round-one"


def test_release_tracks_loss_of_the_published_round(tmp_path: Path) -> None:
    client = make_client(tmp_path, patience=10, max_pending=10)
    submit(client, 1, b"r1")
    report(client, 1, 0.42)
    publish(client, 1)

    response = client.get("/release")
    assert response.headers["x-release-loss"] == "0.42"
    assert response.headers["x-round"] == "1"
    info = client.get("/releases").json()["release"]
    assert info["loss"] == 0.42
    assert info["round"] == 1

