import base64
import hashlib
import json
import subprocess
import sys

import pytest
import yaml

from mighte import cli, publish
from mighte.util import digest, write_json


@pytest.fixture
def reviewed(tmp_path, monkeypatch):
    run = tmp_path / "runs/official_submissions/2026-10-10/fixture"
    manifest = {"run_id": "official_submissions/2026-10-10/fixture", "reference_date": "2026-10-10",
                "preview": False, "quick": False, "settings": {"runtime": {"num_bags": 100}},
                "output_hashes": {"model-output/example.csv": "forecast-hash"}}
    write_json(run / "manifest.json", manifest)
    directory = tmp_path / "reports" / manifest["run_id"]
    write_json(directory / "report-data.json", {"manifest": manifest})
    (directory / "index.html").write_text("<!doctype html><p>Reviewed forecast</p>")
    write_json(directory / "review.json", {"run_id": manifest["run_id"],
        "manifest_sha256": digest(run / "manifest.json"),
        "data_sha256": digest(directory / "report-data.json"),
        "report_sha256": digest(directory / "index.html")})
    monkeypatch.setattr(publish, "verify_run", lambda *args: manifest)
    return tmp_path, run, directory, manifest


def test_preparation_preserves_exact_reviewed_bytes(reviewed):
    root, run, directory, manifest = reviewed
    html, metadata = publish.prepare_publication(root, run)
    assert html == (directory / "index.html").read_bytes()
    assert metadata["forecast_output_hashes"] == manifest["output_hashes"]


def test_pending_pr_comparison_cannot_be_published_even_if_copied_to_official_report(reviewed):
    root, run, directory, manifest = reviewed
    write_json(directory / "report-data.json", {"manifest": manifest, "included_prs": [{"number": 3766}]})
    review = json.loads((directory / "review.json").read_text())
    review["data_sha256"] = digest(directory / "report-data.json")
    write_json(directory / "review.json", review)
    with pytest.raises(ValueError, match="pending PR forecasts are local-only"):
        publish.prepare_publication(root, run)


@pytest.mark.parametrize("changed", ["index.html", "report-data.json", "manifest.json"])
def test_changed_artifacts_require_another_review(reviewed, changed):
    root, run, directory, _ = reviewed
    path = (run if changed == "manifest.json" else directory) / changed
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="changed after review"):
        publish.prepare_publication(root, run)


def test_preview_and_reduced_fit_guards(reviewed):
    root, run, directory, manifest = reviewed
    manifest["preview"] = True
    with pytest.raises(ValueError, match="--preview explicitly"):
        publish.prepare_publication(root, run)
    manifest["quick"] = True
    with pytest.raises(ValueError, match="100-fit"):
        publish.prepare_publication(root, run, preview=True)
    manifest["preview"] = manifest["quick"] = False
    (directory / "review.json").unlink()
    with pytest.raises(ValueError, match="Build and review"):
        publish.prepare_publication(root, run)


@pytest.mark.parametrize("remote,expected", [
    ("https://github.com/owner/flusight_2026.git", "owner/flusight_2026"),
    ("git@github.com:owner/flusight_2026.git", "owner/flusight_2026"),
    ("https://github.com/owner/FluSight-forecast-hub.git", None)])
def test_destination_comes_from_pipeline_origin(tmp_path, monkeypatch, remote, expected):
    monkeypatch.setattr(publish.subprocess, "run", lambda *a, **k:
                        subprocess.CompletedProcess([], 0, stdout=remote))
    if expected:
        assert publish.repository(tmp_path) == expected
    else:
        with pytest.raises(ValueError, match="never the forecast hub"):
            publish.repository(tmp_path)


@pytest.mark.parametrize("existing", [False, True])
def test_publish_uploads_only_report_and_dispatches_exact_commit(reviewed, monkeypatch, existing):
    root, run, _, _ = reviewed
    html, metadata = publish.prepare_publication(root, run)
    calls = []
    api = "repos/owner/flusight_2026"

    def github(arguments, payload=None):
        endpoint = arguments[1]
        calls.append((arguments, payload))
        assert endpoint.startswith(api) and "pulls" not in endpoint
        if endpoint == api:
            return {"default_branch": "main"}
        if endpoint == api + "/pages":
            return {"build_type": "workflow", "html_url": "https://owner.github.io/flusight_2026/"}
        if endpoint.endswith("/actions/workflows/pages.yml"):
            return {"state": "active"}
        if "/git/ref/heads/" in endpoint:
            if not existing:
                raise RuntimeError("gh: Not Found (HTTP 404)")
            return {"object": {"sha": "previous-commit"}}
        if endpoint.endswith("/git/trees/previous-commit"):
            return {"tree": [{"path": name} for name in publish.SITE_FILES]}
        if "/contents/publication.json?" in endpoint:
            return {"content": base64.b64encode(json.dumps({"generator": publish.GENERATOR}).encode()).decode()}
        if endpoint.endswith("/dispatches"):
            assert payload == {"ref": "main", "inputs": {"dashboard_commit": "reviewed-commit"}}
            return None
        pytest.fail(f"Unexpected endpoint: {endpoint}")

    uploads = []

    def upload(actual_root, repo, content, publication, head):
        assert actual_root == root and repo == "owner/flusight_2026" and content == html
        assert publication["report_sha256"] == metadata["report_sha256"]
        assert head == ("previous-commit" if existing else None)
        uploads.append(publication)
        return "reviewed-commit"

    monkeypatch.setattr(publish, "gh_json", github)
    monkeypatch.setattr(publish, "_push_dashboard", upload)
    receipt = publish.publish_report(root, "owner/flusight_2026", html, metadata)
    assert len(uploads) == 1
    assert receipt["status"] == "requested" and receipt["commit"] == "reviewed-commit"
    assert json.loads((root / ".runtime/pages-publication.json").read_text()) == receipt
    assert calls[-1][0][1].endswith("/dispatches")


def test_rejects_hub_destination_before_any_network_request(reviewed, monkeypatch):
    root, run, _, _ = reviewed
    html, metadata = publish.prepare_publication(root, run)
    monkeypatch.setattr(publish, "gh_json", lambda *a, **k: pytest.fail("No network request allowed"))
    with pytest.raises(ValueError, match="Invalid pipeline repository"):
        publish.publish_report(root, "cdcepi/FluSight-forecast-hub", html, metadata)
    with pytest.raises(ValueError, match="bytes differ"):
        publish.publish_report(root, "owner/flusight_2026", html + b"changed", metadata)


@pytest.mark.parametrize("problem,message", [("files", "unrelated files"),
                                             ("owner", "not created by MIGHTE"),
                                             ("network", "HTTP 502")])
def test_existing_branch_and_network_errors_never_trigger_writes(reviewed, monkeypatch, problem, message):
    root, run, _, _ = reviewed
    html, metadata = publish.prepare_publication(root, run)

    def github(arguments, payload=None):
        assert payload is None, "Must reject this publication before creating GitHub objects"
        endpoint = arguments[1]
        if endpoint.endswith("/pages"):
            return {"build_type": "workflow"}
        if "/git/ref/heads/" in endpoint:
            if problem == "network":
                raise RuntimeError("HTTP 502")
            return {"object": {"sha": "previous"}}
        if "/git/trees/" in endpoint:
            names = publish.SITE_FILES | ({"unrelated.txt"} if problem == "files" else set())
            return {"tree": [{"path": name} for name in names]}
        if "/contents/" in endpoint:
            return {"content": base64.b64encode(b'{}').decode()}
        return {"default_branch": "main"}

    monkeypatch.setattr(publish, "gh_json", github)
    with pytest.raises((ValueError, RuntimeError), match=message):
        publish.publish_report(root, "owner/flusight_2026", html, metadata)


def test_publish_cancellation_has_no_external_effect(root, monkeypatch, capsys):
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["mighte", "publish", "--preview"])
    monkeypatch.setattr(cli, "latest_run", lambda *a, **k: root / "runs/example")
    monkeypatch.setattr(cli, "prepare_publication", lambda *a, **k:
                        (b"report", {"reference_date": "2026-09-26", "preview": True}))
    monkeypatch.setattr(cli, "repository", lambda *a: "owner/flusight_2026")
    monkeypatch.setattr("builtins.input", lambda prompt: "cancel")
    monkeypatch.setattr(cli, "publish_report", lambda *a: pytest.fail("Publication was cancelled"))
    monkeypatch.setattr(cli, "archive_run", lambda *a: pytest.fail("Publication was cancelled"))
    monkeypatch.setattr(cli, "submit", lambda *a: pytest.fail("Never submit when publishing"))
    cli.main()
    assert "Publication cancelled" in capsys.readouterr().out


def test_confirmed_publication_also_archives_the_forecast_files(root, monkeypatch, capsys):
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["mighte", "publish", "--preview"])
    monkeypatch.setattr(cli, "latest_run", lambda *a, **k: root / "runs/example")
    metadata = {"reference_date": "2026-09-26", "preview": True}
    monkeypatch.setattr(cli, "prepare_publication", lambda *a, **k: (b"report", metadata))
    monkeypatch.setattr(cli, "repository", lambda *a: "owner/flusight_2026")
    monkeypatch.setattr("builtins.input", lambda prompt: "publish")
    calls = []
    monkeypatch.setattr(cli, "publish_report", lambda *a: calls.append("dashboard") or {"url": "site", "workflow_url": "status"})
    monkeypatch.setattr(cli, "archive_run", lambda _, repo, data: calls.append((repo, data)) or "archive-url")
    cli.main()
    assert calls == ["dashboard", ("owner/flusight_2026", metadata)]
    assert "Forecast files: archive-url" in capsys.readouterr().out


def archived_run(root, kind):
    run = root / "runs" / kind / "2026-10-10/fixture"
    hashes = {}
    for model in ["MIGHTE-Base", "MIGHTE-Linear", "MIGHTE-Nsemble"]:
        path = run / f"model-output/{model}/2026-10-10-{model}.csv"
        path.parent.mkdir(parents=True)
        path.write_text(f"{model} forecast\n")
        hashes[str(path.relative_to(run))] = digest(path)
    write_json(run / "manifest.json", {"run_id": f"{kind}/2026-10-10/fixture"})
    write_json(run / "data-audit.json", {"notices": []})
    return run, {"run_id": f"{kind}/2026-10-10/fixture", "reference_date": "2026-10-10",
                 "preview": kind == "previews", "forecast_output_hashes": hashes}


@pytest.mark.parametrize("kind", ["official_submissions", "previews"])
def test_archive_commits_the_run_files_to_main_under_their_kind_and_date(tmp_path, monkeypatch, kind):
    run, metadata = archived_run(tmp_path, kind)
    api = "repos/owner/flusight_2026"
    blobs, calls = [], []

    def github(arguments, payload=None):
        endpoint = arguments[1]
        calls.append(endpoint)
        assert endpoint.startswith(api) and "pulls" not in endpoint
        if endpoint == api:
            return {"default_branch": "main"}
        if endpoint == f"{api}/git/ref/heads/main":
            return {"object": {"sha": "previous-commit"}}
        if endpoint == f"{api}/git/commits/previous-commit":
            return {"tree": {"sha": "previous-tree"}}
        if endpoint.endswith("/git/blobs"):
            blobs.append(base64.b64decode(payload["content"]))
            return {"sha": f"blob-{len(blobs) - 1}"}
        if endpoint.endswith("/git/trees"):
            assert payload["base_tree"] == "previous-tree"
            files = {entry["path"]: blobs[int(entry["sha"].removeprefix("blob-"))] for entry in payload["tree"]}
            expected = [*(run / name for name in metadata["forecast_output_hashes"]),
                        run / "manifest.json", run / "data-audit.json"]
            assert files == {f"forecasts/{kind}/2026-10-10/{path.name}": path.read_bytes() for path in expected}
            return {"sha": "archive-tree"}
        if endpoint.endswith("/git/commits"):
            assert payload["tree"] == "archive-tree" and payload["parents"] == ["previous-commit"]
            return {"sha": "archive-commit"}
        if endpoint == f"{api}/git/refs/heads/main":
            assert payload == {"sha": "archive-commit", "force": False}
            return None
        pytest.fail(f"Unexpected endpoint: {endpoint}")

    monkeypatch.setattr(publish, "gh_json", github)
    url = publish.archive_run(tmp_path, "owner/flusight_2026", metadata)
    assert url == f"https://github.com/owner/flusight_2026/tree/main/forecasts/{kind}/2026-10-10"
    assert calls[-1] == f"{api}/git/refs/heads/main"


def test_republishing_identical_files_adds_no_archive_commit(tmp_path, monkeypatch):
    _, metadata = archived_run(tmp_path, "official_submissions")

    def github(arguments, payload=None):
        endpoint = arguments[1]
        if endpoint == "repos/owner/flusight_2026":
            return {"default_branch": "main"}
        if "/git/ref/heads/" in endpoint:
            return {"object": {"sha": "previous-commit"}}
        if endpoint.endswith("/git/commits/previous-commit"):
            return {"tree": {"sha": "same-tree"}}
        if endpoint.endswith("/git/blobs"):
            return {"sha": "blob"}
        if endpoint.endswith("/git/trees"):
            return {"sha": "same-tree"}
        pytest.fail(f"No commit or branch update expected: {endpoint}")

    monkeypatch.setattr(publish, "gh_json", github)
    publish.archive_run(tmp_path, "owner/flusight_2026", metadata)


def test_archive_refuses_changed_forecasts_and_the_hub_before_any_request(tmp_path, monkeypatch):
    run, metadata = archived_run(tmp_path, "official_submissions")
    monkeypatch.setattr(publish, "gh_json", lambda *a, **k: pytest.fail("No network request allowed"))
    with pytest.raises(ValueError, match="Invalid pipeline repository"):
        publish.archive_run(tmp_path, "cdcepi/FluSight-forecast-hub", metadata)
    (run / next(iter(metadata["forecast_output_hashes"]))).write_text("edited\n")
    with pytest.raises(ValueError, match="changed after review"):
        publish.archive_run(tmp_path, "owner/flusight_2026", metadata)


def test_deployment_is_explicit_and_checks_artifact_hash(root, tmp_path):
    workflow = yaml.load((root / ".github/workflows/pages.yml").read_text(), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"workflow_dispatch"}
    jobs = workflow["jobs"]
    prepare_steps = jobs["prepare"]["steps"]
    deploy = jobs["deploy"]
    assert deploy["needs"] == "prepare"
    assert any(step.get("uses", "").startswith("actions/upload-pages-artifact@") for step in prepare_steps)
    assert any(step.get("uses", "").startswith("actions/deploy-pages@") for step in deploy["steps"])
    assert prepare_steps[0]["with"]["ref"] == "${{ inputs.dashboard_commit }}"
    script = next(step["run"] for step in prepare_steps if "run" in step)
    script = script.removeprefix("python - <<'PY'\n").removesuffix("PY\n")
    source = tmp_path / "reviewed"
    source.mkdir()
    (source / ".git").mkdir()
    (source / ".nojekyll").touch()
    html = b"<!doctype html><p>Reviewed preview</p>"
    (source / "index.html").write_bytes(html)
    write_json(source / "publication.json", {"generator": publish.GENERATOR,
               "report_sha256": hashlib.sha256(html).hexdigest()})
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert {p.name for p in (tmp_path / "_site").iterdir()} == publish.SITE_FILES
    assert (tmp_path / "_site/index.html").read_bytes() == html
    (source / "index.html").write_bytes(b"unreviewed")
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True)
    assert result.returncode != 0
