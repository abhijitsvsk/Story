import json
from io import BytesIO
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient

from story.api import create_app
from story.access import OwnerAccess, hash_password
from story.importer import import_pka_export
from tests.conftest import build_pka_export


ORIGIN = "https://story.example"
PASSWORD = "a private fixture passphrase"


def test_hosted_sign_in_protects_projects_and_revokes_sessions(tmp_db, tmp_path):
    assert import_pka_export(tmp_db, build_pka_export(tmp_path)).status == "SUCCESS"
    access = OwnerAccess(ORIGIN, hash_password(PASSWORD))
    app = create_app(tmp_db, access=access)
    browser = TestClient(app, base_url=ORIGIN)

    assert browser.get("/api/health").json() == {"status": "ok"}
    assert browser.get("/api/projects").status_code == 401
    original = browser.get("/projects/demo-proj/series", follow_redirects=False)
    assert original.status_code == 303
    assert browser.get(original.headers["location"]).status_code == 200
    headers = {"Origin": ORIGIN}
    assert browser.post("/sign-in", data={"password": "wrong"}, headers=headers).status_code == 401
    signed_in = browser.post(
        "/sign-in", data={"password": PASSWORD, "next": "//elsewhere.example"},
        headers=headers, follow_redirects=False,
    )
    assert signed_in.status_code == 303 and signed_in.headers["location"] == "/"
    assert all(flag in signed_in.headers["set-cookie"].lower() for flag in ("secure", "httponly", "samesite=lax"))
    assert browser.get("/api/projects").json()["projects"][0]["project_id"] == "demo-proj"

    archive_path = str(build_pka_export(tmp_path / "second", project_id="other"))
    assert browser.post("/api/import", json={"export_path": archive_path}).status_code == 403
    assert browser.post("/api/import", json={"export_path": archive_path}, headers=headers).status_code == 403
    assert browser.get("/api/projects/other").status_code == 404
    assert browser.post("/sign-out", headers={"Origin": "https://elsewhere.example"}).status_code == 403
    assert browser.get("/api/projects").status_code == 200

    replay = TestClient(app, base_url=ORIGIN, cookies=dict(browser.cookies))
    assert browser.post("/sign-out", headers=headers, follow_redirects=False).status_code == 303
    assert browser.get("/api/projects").status_code == 401
    assert replay.get("/api/projects").status_code == 401


def test_hosted_upload_accepts_an_export_and_rejects_escaping_entries(tmp_db, tmp_path):
    browser = TestClient(create_app(tmp_db, access=OwnerAccess(ORIGIN, hash_password(PASSWORD))), base_url=ORIGIN)
    headers = {"Origin": ORIGIN}
    assert browser.post("/sign-in", data={"password": PASSWORD}, headers=headers, follow_redirects=False).status_code == 303
    export = build_pka_export(tmp_path)

    def archive(bad_path=None):
        data = BytesIO()
        with ZipFile(data, "w") as bundle:
            for item in export.rglob("*"):
                if item.is_file():
                    bundle.write(item, item.relative_to(export).as_posix())
            if bad_path:
                bundle.writestr(bad_path, "outside")
        return data.getvalue()

    bad = browser.post("/api/import-zip", files={"archive": ("export.zip", archive("../escaped"))}, headers=headers)
    assert bad.status_code == 400
    assert browser.get("/api/projects").json() == {"projects": []}
    result = browser.post("/api/import-zip", files={"archive": ("export.zip", archive())}, headers=headers)
    assert result.status_code == 200, result.text
    assert result.json()["status"] == "SUCCESS"
    assert browser.get("/api/projects/demo-proj").status_code == 200


def test_remote_worker_runs_durable_analysis_without_an_owner_browser(tmp_db, tmp_path):
    from story.analysis_jobs import enqueue_analysis, inspect_job

    imported = import_pka_export(tmp_db, build_pka_export(tmp_path))
    job = enqueue_analysis(tmp_db, "demo-proj", "remote-tick", imported.manifest_sha256)
    token = "a-fictional-worker-secret-of-sufficient-length"
    browser = TestClient(create_app(tmp_db, access=OwnerAccess(ORIGIN, hash_password(PASSWORD)), worker_token=token), base_url=ORIGIN)
    endpoint = "/internal/jobs/tick"
    assert browser.post(endpoint).status_code == 401
    assert inspect_job(tmp_db, "demo-proj", job["job_id"])["status"] == "queued"
    headers = {"Authorization": f"Bearer {token}"}
    assert browser.get("/api/projects", headers=headers).status_code == 401
    assert browser.post(endpoint, headers=headers).json()["analysis"] == "succeeded"
    assert browser.post(endpoint, headers=headers).json()["analysis"] is None


def test_public_runtime_refuses_to_start_without_hosted_configuration(monkeypatch):
    from story.api import create_runtime_app

    for name in ("STORY_PUBLIC_ORIGIN", "STORY_OWNER_PASSWORD_HASH", "STORY_DATABASE_URL",
                 "STORY_NEON_AUTH_URL", "STORY_NEON_AUTH_OWNER_EMAIL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("STORY_HOST", "0.0.0.0")
    with pytest.raises(RuntimeError, match="STORY_PUBLIC_ORIGIN"):
        create_runtime_app()
    monkeypatch.setenv("STORY_PUBLIC_ORIGIN", ORIGIN)
    monkeypatch.setenv("STORY_OWNER_PASSWORD_HASH", hash_password(PASSWORD))
    with pytest.raises(RuntimeError, match="durable PostgreSQL"):
        create_runtime_app()


def test_hosted_neon_auth_accepts_only_the_verified_owner(tmp_db, monkeypatch):
    from story import access as access_module

    auth_url = "https://ep-fixture.neonauth.ap-southeast-1.aws.neon.tech/story/auth"
    owner = "owner@example.test"
    response_user = {"id": "verified-owner", "email": owner, "emailVerified": False}
    calls = []

    class AuthResponse(BytesIO):
        status = 200

    class FakeNeon:
        def open(self, request, timeout):
            calls.append((request.full_url, request.get_header("Origin"), json.loads(request.data)))
            if request.full_url.endswith("/email-otp/send-verification-otp"):
                return AuthResponse(b'{"success": true}')
            return AuthResponse(json.dumps({"user": response_user, "token": "private-neon-session-token"}).encode())

    monkeypatch.setattr(access_module, "build_opener", lambda *_: FakeNeon())
    monkeypatch.setenv("STORY_PUBLIC_ORIGIN", ORIGIN)
    monkeypatch.setenv("STORY_OWNER_PASSWORD_HASH", hash_password(PASSWORD))
    monkeypatch.setenv("STORY_NEON_AUTH_URL", auth_url)
    monkeypatch.setenv("STORY_NEON_AUTH_OWNER_EMAIL", owner)
    browser = TestClient(create_app(tmp_db, access=OwnerAccess.from_environment()), base_url=ORIGIN)
    assert "Owner email" in browser.get("/sign-in").text
    headers = {"Origin": ORIGIN}
    send_code = {"email": owner, "action": "send-code"}
    assert browser.post("/sign-in", data={**send_code, "email": "other@example.test"}, headers=headers).status_code == 200
    assert calls == []
    assert browser.post("/sign-in", data=send_code, headers={"Origin": "https://elsewhere.example"}).status_code == 403
    assert calls == []
    sent = browser.post("/sign-in", data=send_code, headers=headers)
    assert sent.status_code == 200 and "Check your email" in sent.text
    assert calls == [(auth_url + "/email-otp/send-verification-otp", ORIGIN, {"email": owner, "type": "sign-in"})]
    assert browser.get("/api/projects").status_code == 401
    credentials = {"email": owner, "otp": "123456"}
    assert browser.post("/sign-in", data=credentials, headers=headers).status_code == 401
    assert calls[-1] == (auth_url + "/sign-in/email-otp", ORIGIN, credentials)
    response_user["emailVerified"] = True
    signed_in = browser.post("/sign-in", data=credentials, headers=headers, follow_redirects=False)
    assert signed_in.status_code == 303
    assert "private-neon-session-token" not in signed_in.headers["set-cookie"]
    assert browser.get("/api/projects").status_code == 200
    assert browser.post("/sign-out", headers=headers, follow_redirects=False).status_code == 303
    assert browser.get("/api/projects").status_code == 401
