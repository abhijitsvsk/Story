"""CLI and local server entrypoint for Story (`python -m story`)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from getpass import getpass
from pathlib import Path
from time import sleep

import uvicorn

from story.config import get_settings
from story.importer import import_pka_export


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="story", description="Story local application CLI")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("hash-password", help="Generate the password hash for the hosted Story owner")
    subparsers.add_parser("register-telegram-webhook", help="Connect the configured bot to the hosted Story endpoint")
    copy_parser = subparsers.add_parser("copy-to-postgres", help="Copy a local Story snapshot into an empty PostgreSQL workspace")
    copy_parser.add_argument("source", type=Path)

    serve_parser = subparsers.add_parser("serve", help="Run the local Story web server")
    serve_parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve_parser.add_argument("--port", type=int, default=get_settings().port, help="Bind port (default: 8000)")
    serve_parser.add_argument("--db", type=Path, default=get_settings().db_path, help="SQLite database path")

    import_parser = subparsers.add_parser("import", help="Import a PKA content export directory")
    import_parser.add_argument("export_dir", type=Path, help="Path to PKA export directory containing manifest.json")
    import_parser.add_argument("--db", type=Path, default=get_settings().db_path, help="SQLite database path")

    worker_parser = subparsers.add_parser("work", help="Process due local analysis jobs")
    worker_parser.add_argument("--db", type=Path, default=get_settings().db_path, help="SQLite database path")
    worker_parser.add_argument("--watch", action="store_true", help="Keep processing until stopped")

    args = parser.parse_args(argv)

    if args.command == "hash-password":
        from story.access import hash_password

        password = getpass("Owner passphrase: ")
        if password != getpass("Repeat passphrase: "):
            parser.error("Passphrases did not match.")
        try:
            print(hash_password(password))
        except ValueError as error:
            parser.error(str(error))
        return 0

    if args.command == "register-telegram-webhook":
        from story.access import OwnerAccess
        from story.telegram import TelegramBot, TelegramUnavailable

        try:
            access = OwnerAccess.from_environment()
            if access is None:
                raise ValueError("Configure Hosted Story owner access before registering the webhook.")
            bot = TelegramBot(os.environ.get("TELEGRAM_BOT_TOKEN", ""), os.environ.get("TELEGRAM_WEBHOOK_SECRET", ""),
                              os.environ.get("TELEGRAM_BOT_USERNAME", ""))
            configured = bot.call("setWebhook", {
                "url": access.origin + "/telegram/webhook", "secret_token": bot.secret,
                "allowed_updates": ["message", "callback_query"], "max_connections": 5,
            })
        except (TelegramUnavailable, ValueError):
            print("Could not register the webhook. Check the staging origin and Telegram configuration.", file=sys.stderr)
            return 1
        if configured is not True:
            print("Telegram did not confirm webhook registration.", file=sys.stderr)
            return 1
        print("Telegram confirmed webhook registration.")
        return 0

    if args.command == "copy-to-postgres":
        from story.cutover import copy_sqlite_story
        from story.db import PostgresDatabase

        target = get_settings().database_url
        if not target:
            parser.error("Configure STORY_DATABASE_URL for the empty target database.")
        try:
            counts = copy_sqlite_story(args.source, PostgresDatabase(target, os.environ.get("STORY_DATABASE_SCHEMA", "public")))
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        print(json.dumps(counts, indent=2))
        return 0

    if args.command == "import":
        result = import_pka_export(args.db, args.export_dir)
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return 0 if result.status in {"SUCCESS", "SKIPPED_UNCHANGED"} else 1

    if args.command == "work":
        from story.analysis_jobs import work_one

        if args.watch:
            try:
                while True:
                    job = work_one(args.db)
                    if job is None:
                        sleep(5)
                    else:
                        print(json.dumps(job, ensure_ascii=False), flush=True)
            except KeyboardInterrupt:
                return 0
        job = work_one(args.db)
        print(json.dumps(job, indent=2, ensure_ascii=False))
        return 1 if job and job["status"] == "failed" else 0

    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", get_settings().port)
    db_path = getattr(args, "db", get_settings().db_path)
    if host not in {"127.0.0.1", "localhost"}:
        parser.error("The unauthenticated Story server requires a loopback bind (127.0.0.1 or localhost).")

    from story.api import create_app
    from story.hosted_pilot import HostedPilot

    try:
        hosted = HostedPilot.from_environment()
    except ValueError as error:
        print(f"Hosted generation disabled. {error}", file=sys.stderr)
        hosted = None
    app = create_app(db_path=db_path, hosted_pilot=hosted)
    uvicorn.run(app, host=host, port=port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
