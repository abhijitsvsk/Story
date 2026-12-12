"""Private Telegram pairing, review actions and a durable notification outbox."""

from __future__ import annotations

import json
import re
import secrets
from time import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

from story.access import token_digest
from story.db import Database, db_session
from story.privacy import sanitise_text


PAIRING_SECONDS = 300
REVIEW_SECONDS = 86400
ACTOR = "owner:telegram"
DECISIONS = {"a": "approved", "e": "changes_requested", "r": "rejected"}
PROJECT_EVENTS = {
    "imported": "New source activity was imported.",
    "outline_saved": "A reviewed outline was saved.",
    "analysis_ready": "Analysis is ready. Open Story to review the project timeline or suggest an outline.",
    "analysis_failed": "Analysis could not finish. Open Story to check the project job.",
    "generation_failed": "Draft generation needs attention. Open Story to review the project.",
}


class TelegramUnavailable(Exception):
    def __init__(self, state: str, retry_after: int = 0) -> None:
        self.state = state
        self.retry_after = retry_after


class TelegramBot:
    def __init__(self, token: str, secret: str, username: str) -> None:
        if (not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token)
                or not re.fullmatch(r"[A-Za-z0-9_-]{24,256}", secret)
                or not re.fullmatch(r"[A-Za-z0-9_]{5,32}", username)):
            raise ValueError("Configure a Telegram bot token, username, and a separate webhook secret.")
        self._token = token
        self.secret = secret
        self.username = username

    def call(self, method: str, payload: dict):
        request = Request(
            f"https://api.telegram.org/bot{self._token}/{method}",
            data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=8) as response:
                result = json.loads(response.read(16384))
        except HTTPError as error:
            if error.code == 429:
                with error:
                    try:
                        delay = int(json.loads(error.read(8192))["parameters"]["retry_after"])
                    except (KeyError, TypeError, ValueError):
                        delay = 60
                raise TelegramUnavailable("ready", max(1, min(delay, REVIEW_SECONDS))) from None
            error.close()
            raise TelegramUnavailable("blocked" if 400 <= error.code < 500 else "delivery_unknown") from None
        except (URLError, OSError, ValueError):
            raise TelegramUnavailable("delivery_unknown") from None
        if not isinstance(result, dict) or result.get("ok") is not True:
            raise TelegramUnavailable("delivery_unknown")
        return result.get("result")

    def send(self, chat: int, text: str, buttons: list) -> int:
        message = self.call("sendMessage", {
            "chat_id": chat, "text": text, "reply_markup": {"inline_keyboard": buttons},
            "link_preview_options": {"is_disabled": True},
        })
        if not isinstance(message, dict) or not isinstance(message.get("message_id"), int):
            raise TelegramUnavailable("delivery_unknown")
        return message["message_id"]


def create_pairing(db: Database) -> str:
    code = secrets.token_urlsafe(18)
    with db_session(db) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM story_telegram_pairing")
        conn.execute("INSERT INTO story_telegram_pairing VALUES (?, ?)", (token_digest(code), time() + PAIRING_SECONDS))
    return code


def unlink(db: Database) -> None:
    with db_session(db) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM story_telegram_pairing")
        conn.execute("DELETE FROM story_telegram_link")
        conn.execute("DELETE FROM story_telegram_consent")


def settings(db: Database) -> dict:
    with db_session(db) as conn:
        link = conn.execute("SELECT 1 FROM story_telegram_link WHERE slot = 1").fetchone()
        grants = conn.execute("""
            SELECT c.project_id, c.preview FROM story_telegram_consent c
            JOIN story_telegram_link t ON t.link_id = c.link_id
            """).fetchall()
        counts = conn.execute("""
            SELECT state, COUNT(*) AS total FROM (
              SELECT n.state FROM story_telegram_outbox n JOIN story_telegram_consent c ON c.grant_id = n.grant_id
              UNION ALL
              SELECT n.state FROM story_telegram_project_events n JOIN story_telegram_consent c ON c.grant_id = n.grant_id
            ) AS deliveries
            WHERE state IN ('blocked', 'delivery_unknown') GROUP BY state
            """).fetchall()
        return {"linked": link is not None, "projects": {row["project_id"]: bool(row["preview"]) for row in grants},
                "delivery_issues": sum(row["total"] for row in counts)}


def consent(db: Database, project: str, preview: bool | None) -> None:
    from story.canonical import StoryConflict, StoryNotFound

    with db_session(db) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("SELECT 1 FROM projects WHERE project_id = ?", (project,)).fetchone() is None:
            raise StoryNotFound("Project not found.")
        if preview is None:
            conn.execute("DELETE FROM story_telegram_consent WHERE project_id = ?", (project,))
            return
        link = conn.execute("SELECT link_id FROM story_telegram_link WHERE slot = 1").fetchone()
        if link is None:
            raise StoryConflict("Pair your private Telegram chat first.")
        previous = _consent(conn, project)
        if previous and previous["preview"] == int(preview):
            return
        conn.execute("""
            INSERT INTO story_telegram_consent VALUES (?, ?, ?, ?)
            ON CONFLICT (project_id) DO UPDATE SET
              link_id = excluded.link_id, grant_id = excluded.grant_id, preview = excluded.preview
            """, (project, link["link_id"], uuid4().hex, int(preview)))


def _consent(conn, project):
    return conn.execute("""
        SELECT c.*, t.user_id, t.chat_id FROM story_telegram_consent c
        JOIN story_telegram_link t ON t.link_id = c.link_id
        WHERE c.project_id = ?
        """, (project,)).fetchone()


def enqueue_review(conn, project: str, series: str, revision: str, content_hash: str) -> None:
    grant = _consent(conn, project)
    if grant:
        now = time()
        conn.execute("""
            INSERT INTO story_telegram_outbox VALUES (?, ?, ?, ?, ?, ?, 'ready', ?, ?, NULL)
            ON CONFLICT (revision_id) DO NOTHING
            """, (secrets.token_urlsafe(18), project, series, revision, content_hash,
                  grant["grant_id"], now, now + REVIEW_SECONDS))


def enqueue_project_update(conn, project: str, kind: str, source_key: str) -> None:
    if kind not in PROJECT_EVENTS:
        raise ValueError("Unknown Telegram project event.")
    grant = _consent(conn, project)
    if grant:
        now = time()
        event_id = token_digest(json.dumps([project, kind, source_key]))
        conn.execute("""
            INSERT INTO story_telegram_project_events VALUES (?, ?, ?, ?, 'ready', ?, ?)
            ON CONFLICT (event_id) DO NOTHING
            """, (event_id, project, grant["grant_id"], kind, now, now + REVIEW_SECONDS))


def _private_message(message: dict, user) -> bool:
    chat = message.get("chat", {})
    return isinstance(user, int) and user > 0 and chat.get("id") == user and chat.get("type") == "private"


def _consume_pairing(conn, code: str, user: int) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9_-]{24}", code):
        return {"ok": True}
    used = conn.execute("DELETE FROM story_telegram_pairing WHERE digest = ? AND expires_at > ?",
                        (token_digest(code), time())).rowcount
    if not used:
        return {"ok": True}
    conn.execute("""
        INSERT INTO story_telegram_link VALUES (1, ?, ?, ?)
        ON CONFLICT (slot) DO UPDATE SET link_id = excluded.link_id,
          user_id = excluded.user_id, chat_id = excluded.chat_id
        """, (uuid4().hex, user, user))
    conn.execute("DELETE FROM story_telegram_consent")
    return {"method": "sendMessage", "chat_id": user, "text": "Telegram is linked. Choose project permissions in Story."}


def _review(conn, notification, user: int, decision: str, notes: str = "") -> str:
    from story import canonical

    if not notification or notification["expires_at"] <= time():
        return "This review is unavailable. Open Story for the current draft."
    grant = _consent(conn, notification["project_id"])
    if not grant or grant["grant_id"] != notification["grant_id"] or grant["user_id"] != user or not grant["preview"]:
        return "This review is unavailable. Open Story for the current draft."
    review = canonical.ReviewInput(decision=decision, expected_content_hash=notification["content_hash"], notes=notes)
    try:
        canonical.review_in_transaction(conn, notification["project_id"], notification["series_id"],
                                        notification["revision_id"], review, actor=ACTOR)
    except (canonical.StoryConflict, canonical.StoryNotFound):
        return "This review has changed. Open Story for the current draft."
    return {"approved": "Draft approved.", "rejected": "Draft rejected.",
            "changes_requested": "Change request recorded in Story."}[decision]


def handle_update(db: Database, update: dict) -> dict:
    update_id = update.get("update_id")
    if not isinstance(update_id, int) or not 0 <= update_id < 2**63:
        return {"ok": True}
    with db_session(db) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        inserted = conn.execute("INSERT INTO story_telegram_updates VALUES (?) ON CONFLICT (update_id) DO NOTHING",
                                (update_id,)).rowcount
        if not inserted:
            return {"ok": True}
        if callback := update.get("callback_query"):
            user = callback.get("from", {}).get("id")
            data = callback.get("data", "")
            action = re.fullmatch(r"([A-Za-z0-9_-]{24}):([aer])", data) if isinstance(data, str) else None
            if action and callback.get("id"):
                row = None
                if _private_message(callback.get("message", {}), user):
                    row = conn.execute("SELECT * FROM story_telegram_outbox WHERE notification_id = ? AND state = 'sent'",
                                       (action[1],)).fetchone()
                return {"method": "answerCallbackQuery", "callback_query_id": callback["id"],
                        "text": _review(conn, row, user, DECISIONS[action[2]])}
        if message := update.get("message"):
            user = message.get("from", {}).get("id")
            text = message.get("text", "")
            if _private_message(message, user) and isinstance(text, str):
                if text.startswith("/start "):
                    return _consume_pairing(conn, text.removeprefix("/start ").strip(), user)
                reply_to = message.get("reply_to_message", {}).get("message_id")
                if isinstance(reply_to, int) and text.strip():
                    row = conn.execute("""
                        SELECT o.* FROM story_telegram_outbox o JOIN story_telegram_consent c ON c.grant_id = o.grant_id
                        JOIN story_telegram_link t ON t.link_id = c.link_id
                        WHERE message_id = ? AND state = 'sent' AND t.user_id = ?
                        """, (reply_to, user)).fetchone()
                    if row:
                        return {"method": "sendMessage", "chat_id": user,
                                "text": _review(conn, row, user, "changes_requested", text.strip()[:4000])}
    return {"ok": True}


def _send(bot: TelegramBot, chat: int, text: str, buttons: list, now: float) -> tuple[str, float, int | None]:
    try:
        return "sent", now, bot.send(chat, text, buttons)
    except TelegramUnavailable as error:
        return error.state, now + error.retry_after, None


def _project_label(conn, project: str) -> str:
    row = conn.execute("SELECT project_name FROM projects WHERE project_id = ?", (project,)).fetchone()
    return sanitise_text(row["project_name"])[0][:100] if row else "Story project"


def _work_project_event(db: Database, bot: TelegramBot, origin: str, now: float) -> str | None:
    with db_session(db) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("""
            UPDATE story_telegram_project_events SET state = 'delivery_unknown' WHERE state = 'sending' AND due_at <= ?
            """, (now,))
        row = conn.execute("""
            SELECT * FROM story_telegram_project_events WHERE state = 'ready' AND due_at <= ? ORDER BY due_at LIMIT 1
            """, (now,)).fetchone()
        if row is None:
            return None
        key, project = row["event_id"], row["project_id"]
        grant = _consent(conn, project)
        if not grant or grant["grant_id"] != row["grant_id"] or row["expires_at"] <= now:
            conn.execute("UPDATE story_telegram_project_events SET state = 'discarded' WHERE event_id = ?", (key,))
            return "discarded"
        chat = grant["chat_id"]
        text = f"{_project_label(conn, project)}\n{PROJECT_EVENTS[row['kind']]}"
        buttons = [[{"text": "Open in Story", "url": f"{origin}/projects/{quote(project, safe='')}"}]]
        conn.execute("UPDATE story_telegram_project_events SET state = 'sending', due_at = ? WHERE event_id = ?", (now + 60, key))
    state, due, _ = _send(bot, chat, text, buttons, now)
    with db_session(db) as conn, conn:
        conn.execute("UPDATE story_telegram_project_events SET state = ?, due_at = ? WHERE event_id = ? AND state = 'sending'",
                     (state, due, key))
    return state


def work_one(db: Database, bot: TelegramBot, origin: str) -> str | None:
    now = time()
    return _work_review(db, bot, origin, now) or _work_project_event(db, bot, origin, now)


def _work_review(db: Database, bot: TelegramBot, origin: str, now: float) -> str | None:
    from story import canonical

    with db_session(db) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("UPDATE story_telegram_outbox SET state = 'delivery_unknown' WHERE state = 'sending' AND due_at <= ?", (now,))
        row = conn.execute("SELECT * FROM story_telegram_outbox WHERE state = 'ready' AND due_at <= ? ORDER BY due_at LIMIT 1",
                           (now,)).fetchone()
        if row is None:
            return None
        key = row["notification_id"]
        grant = _consent(conn, row["project_id"])
        valid = grant and grant["grant_id"] == row["grant_id"] and row["expires_at"] > now
        if valid:
            series = canonical._series_state(conn, row["project_id"], row["series_id"])
            revision = canonical._get_revision(series, row["revision_id"])
            valid = revision["status"] == "pending_review" and revision["content_hash"] == row["content_hash"]
        if not valid:
            conn.execute("UPDATE story_telegram_outbox SET state = 'discarded' WHERE notification_id = ?", (key,))
            return "discarded"
        chat = grant["chat_id"]
        platform = revision["platform"]
        episode_number = next(i for i, episode in enumerate(series["outline"]["episodes"], 1)
                              if episode["key"] == revision["episode_key"])
        text = (f"{_project_label(conn, row['project_id'])} · Episode {episode_number}\n"
                f"A {platform} draft is ready for review in Story. Revision {row['revision_id'][:8]}.")
        url = f"{origin}/projects/{quote(row['project_id'], safe='')}/series?" + urlencode({
            "series_id": row["series_id"], "episode_key": revision["episode_key"],
        })
        buttons = [[{"text": "Open in Story", "url": url}]]
        content = revision["content"]
        preview, redactions, _ = sanitise_text(f"{content['title']}\n\n{content['body']}".strip())
        if grant["preview"] and not redactions and len(preview) <= 2500:
            text += "\n\n" + preview + "\n\nReply with a change request or choose a review action."
            buttons.append([
                {"text": label, "callback_data": f"{key}:{action}"}
                for label, action in (("Approve draft", "a"), ("Request changes", "e"), ("Reject draft", "r"))
            ])
        conn.execute("UPDATE story_telegram_outbox SET state = 'sending', due_at = ? WHERE notification_id = ?", (now + 60, key))
    state, due, message_id = _send(bot, chat, text, buttons, now)
    with db_session(db) as conn, conn:
        conn.execute("UPDATE story_telegram_outbox SET state = ?, due_at = ?, message_id = ? WHERE notification_id = ? AND state = 'sending'",
                     (state, due, message_id, key))
    return state
