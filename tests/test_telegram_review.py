import json

from fastapi.testclient import TestClient

from story import canonical
from story.access import OwnerAccess, hash_password
from story.api import create_app
from story.telegram import TelegramBot, work_one
from tests.test_canonical import _outline, _revision


ORIGIN = "https://story.example"
SECRET = "only-an-offline-webhook-secret"
USER = 8_000_000_001


class RecordingBot(TelegramBot):
    def __init__(self):
        super().__init__("12345:fixture_token", SECRET, "story_fixture_bot")
        self.sent = []

    def send(self, chat, text, buttons):
        self.sent.append((chat, text, buttons))
        return len(self.sent)


def test_telegram_pair_consent_approval_replay_and_stale_updates(tmp_db, tmp_path):
    outline = _outline(tmp_db, tmp_path)
    series = canonical.save_outline(tmp_db, "demo-proj", canonical.OutlineInput(**outline))
    bot = RecordingBot()
    passphrase = "a local telegram test passphrase"
    app = create_app(tmp_db, access=OwnerAccess(ORIGIN, hash_password(passphrase)), telegram=bot)
    client = TestClient(app, base_url=ORIGIN)
    editor = {"Origin": ORIGIN}
    assert client.post("/sign-in", data={"password": passphrase}, headers=editor, follow_redirects=False).status_code == 303
    code = client.post("/api/telegram/pair", headers=editor).json()["code"]
    telegram = {"X-Telegram-Bot-Api-Secret-Token": SECRET}

    def update(number, **payload):
        return client.post("/telegram/webhook", json={"update_id": number, **payload}, headers=telegram)

    pair = {"from": {"id": USER}, "chat": {"id": USER, "type": "private"}, "text": f"/start {code}"}
    assert client.post("/telegram/webhook", json={"update_id": 1, "message": pair}).status_code == 401
    assert update(1, message=pair).json()["method"] == "sendMessage"
    assert update(1, message=pair).json() == {"ok": True}

    def save(key, prior=None):
        payload = _revision(series, key, event_id="parent-1:L1")
        payload["expected_revision_id"] = prior
        return canonical.save_revision(tmp_db, "demo-proj", series["series_id"], "intro", "canonical", canonical.RevisionInput(**payload))

    initial = save("before-consent")
    assert work_one(tmp_db, bot, ORIGIN) is None
    consent = "/api/projects/demo-proj/telegram-consent"
    assert client.put(consent, json={"preview": True}, headers=editor).status_code == 200
    shown = save("sent-draft", initial["revision_id"])
    assert work_one(tmp_db, bot, ORIGIN) == "sent"
    chat, text, buttons = bot.sent[0]
    assert chat == USER and shown["content"]["body"] in text
    approve = next(item["callback_data"] for row in buttons for item in row if item["text"] == "Approve draft")

    def callback(number, data, sender=USER):
        return update(number, callback_query={"id": f"cb-{number}", "from": {"id": sender}, "data": data,
                      "message": {"chat": {"id": USER, "type": "private"}}})

    assert "unavailable" in callback(2, approve, USER + 1).json()["text"].lower()
    pending = save("new-draft", shown["revision_id"])
    assert "review" in callback(3, approve).json()["text"].lower()
    assert work_one(tmp_db, bot, ORIGIN) == "sent"
    approval = next(item["callback_data"] for row in bot.sent[-1][2] for item in row if item["text"] == "Approve draft")
    assert "approved" in callback(4, approval).json()["text"].lower()
    assert callback(4, approval).json() == {"ok": True}
    approved = canonical.inspect_revision(tmp_db, "demo-proj", series["series_id"], pending["revision_id"])
    assert approved["status"] == "approved" and approved["actor"] == "owner:telegram"

    save("to-be-revoked", pending["revision_id"])
    assert client.delete(consent, headers=editor).status_code == 200
    assert work_one(tmp_db, bot, ORIGIN) == "discarded"
    assert len(bot.sent) == 2

    assert client.put(consent, json={"preview": True}, headers=editor).status_code == 200
    latest = canonical.get_series(tmp_db, "demo-proj", series["series_id"])["revisions"][-1]
    edited = save("edit-request", latest["revision_id"])
    assert work_one(tmp_db, bot, ORIGIN) == "sent"
    notes = "Shorten the draft and keep the first-person voice."
    reply = {**pair, "text": notes, "reply_to_message": {"message_id": len(bot.sent)}}
    assert update(5, message=reply).json()["text"] == "Change request recorded in Story."
    revision = canonical.inspect_revision(tmp_db, "demo-proj", series["series_id"], edited["revision_id"])
    assert revision["status"] == "changes_requested" and revision["review_notes"] == notes
    preview = canonical.preview_generation(tmp_db, "demo-proj", series["series_id"], "intro", "canonical")
    revision_request = json.loads(preview["messages"][1]["content"])["revision_request"]
    assert revision_request["notes"] == notes and revision_request["draft"] == edited["content"]["body"]
    assert preview["expected_revision_id"] == edited["revision_id"]


def test_telegram_notifications_only_reveal_no_draft_text(tmp_db, tmp_path, monkeypatch):
    from story.importer import import_pka_export
    from story.telegram import TelegramUnavailable, consent, create_pairing, handle_update, settings
    from story import telegram
    from tests.conftest import build_pka_export

    outline = _outline(tmp_db, tmp_path)
    series = canonical.save_outline(tmp_db, "demo-proj", canonical.OutlineInput(**outline))
    bot = RecordingBot()
    code = create_pairing(tmp_db)
    handle_update(tmp_db, {"update_id": 101, "message": {
        "chat": {"id": USER, "type": "private"}, "from": {"id": USER}, "text": f"/start {code}",
    }})
    consent(tmp_db, "demo-proj", False)
    revised = canonical.save_revision(tmp_db, "demo-proj", series["series_id"], "intro", "canonical", canonical.RevisionInput(
        **_revision(series, "notification-only", event_id="parent-1:L1"),
    ))
    assert work_one(tmp_db, bot, ORIGIN) == "sent"
    assert revised["content"]["body"] not in bot.sent[0][1]
    assert all("callback_data" not in item for row in bot.sent[0][2] for item in row)
    updated = build_pka_export(tmp_path / "second", project_name="New project name")
    assert import_pka_export(tmp_db, updated).status == "SUCCESS"
    assert import_pka_export(tmp_db, updated).status == "SKIPPED_UNCHANGED"
    assert work_one(tmp_db, bot, ORIGIN) == "sent"
    assert "New source activity" in bot.sent[-1][1]
    assert work_one(tmp_db, bot, ORIGIN) is None

    old_time = telegram.time()
    attempts = []

    def temporary_limit(*args):
        attempts.append(args)
        if len(attempts) == 1:
            raise TelegramUnavailable("ready", 60)
        return 9001

    monkeypatch.setattr(bot, "send", temporary_limit)
    updated = build_pka_export(tmp_path / "third", project_name="Third import")
    assert import_pka_export(tmp_db, updated).status == "SUCCESS"
    assert work_one(tmp_db, bot, ORIGIN) == "ready"
    assert work_one(tmp_db, bot, ORIGIN) is None
    monkeypatch.setattr(telegram, "time", lambda: old_time + 120)
    assert work_one(tmp_db, bot, ORIGIN) == "sent"
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert settings(tmp_db)["projects"] == {"demo-proj": False}
