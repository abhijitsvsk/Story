# Hosted Story staging

The staging rehearsal uses a single owner, a private database, a synthetic PKA export, and a private test bot. Keep provider credentials in the services’ secret settings. Deploy from a source repository or image you control. Keep conversation exports, private notes and data out of the public source repository. The Docker build context includes the application, static files and dependencies.

## Start the HTTPS app

1. Use the approved Render Free workspace and a fresh Neon Free database. Confirm both account plans and their billing behavior before provisioning. Render’s free filesystem is ephemeral, so put Story’s records in PostgreSQL. Use `/api/health` as the Render health check. [Render free service limits](https://render.com/docs/free) · [Neon Free limits](https://neon.com/blog/neon-free-plan-1-gb-per-project)
2. Set `STORY_DATABASE_URL` in Render’s secret settings to the private PostgreSQL connection string for the `story` database. Story uses TLS for this connection. The default schema is `public`. An optional `STORY_DATABASE_SCHEMA` allows an isolated workspace in an existing database.
3. Set `STORY_PUBLIC_ORIGIN` to the exact HTTPS origin without a path or trailing slash. Add that same origin as a trusted domain in the Neon branch’s Auth configuration. [Neon trusted domains](https://neon.com/docs/auth/guides/configure-domains)
4. Set `STORY_NEON_AUTH_URL` to the branch’s Auth base URL ending in `/story/auth`. Create the owner account through Neon and set `STORY_NEON_AUTH_OWNER_EMAIL` to its email. Disable public email registration. The owner requests a one-time code on Story’s sign-in page and enters the code there to verify ownership. Story accepts only the configured verified owner and issues its own session cookie. A password reset revokes Neon sessions. An existing Story session ends on sign-out or expiration. For a hosted rehearsal without Neon Auth, use `python -m story hash-password` to set `STORY_OWNER_PASSWORD_HASH` and leave both Neon Auth variables unset. [Neon email codes](https://neon.com/docs/auth/guides/plugins/email-otp)
5. Sign in over HTTPS and upload a ZIP containing `manifest.json` and `sessions/` at its root. Use a synthetic export for staging. The UI’s analysis schedule and story revision checks use the PostgreSQL state shared by the web app and remote worker.

## Schedule the worker

Set the same random secret of at least 32 ASCII characters as `STORY_WORKER_TOKEN` on Story and on the Cloudflare Worker. Set `STORY_PUBLIC_ORIGIN` on the Worker. Deploy `deploy/scheduler/wrangler.jsonc` on the Free plan. It schedules a tick every 30 minutes and has no public worker URL. [Cloudflare cron triggers](https://developers.cloudflare.com/workers/configuration/cron-triggers/) · [Workers limits](https://developers.cloudflare.com/workers/platform/limits/)

Each authenticated tick advances due analysis, the optional approved free generation queue, and Telegram delivery. The Worker waits for a successful JSON health check before sending a single authenticated tick. A Render Free cold start can delay delivery. Cloudflare Workers Logs records scheduler failures. Keep the schedule within the verified account limits, and stop it if account limits or billing status change.

## Connect the private Telegram bot

Set `TELEGRAM_BOT_TOKEN`, `TELEGRAM_BOT_USERNAME` (without `@`), and `TELEGRAM_WEBHOOK_SECRET` on Story. The webhook secret is distinct from the worker token and uses only letters, digits, `_`, and `-`. With these same secrets available in a trusted operator environment, run `python -m story register-telegram-webhook`. The command checks the service response. [Telegram Bot API](https://core.telegram.org/bots/api#setwebhook)

In Story, open **Telegram**, create a pairing code and start the bot in a private chat within five minutes. Grant notifications for the synthetic project. Enable draft previews explicitly to receive review buttons. A reply to an eligible preview records a change request against that exact draft. Open the hosted request preview and approve the exact sanitized prompt separately if a revision will use a model API. Protected or long drafts link to the authenticated web view.

## Rehearse backup, restore and laptop-off operation

- For a local-to-cloud cutover, first rehearse `python -m story copy-to-postgres <source.db>` against an empty disposable database. The command uses a read-only SQLite snapshot and preserves source records, outline revisions, decisions and publication receipts. It leaves Telegram links, owner sessions, schedules, and live generation authorizations for the new workspace to configure. It cancels in-flight work in the copied workspace. Keep the original local database as the rollback copy and verify the exact records after restore.
- Queue a synthetic import and analysis, close the operator browser, and confirm a scheduled tick then records a result. Pair the test bot, receive a draft preview, request a change, review the new revision, and approve it. Test a stale button and unlink the test recipient. Verify that a correct approval is visible in Story and that an approved export matches the reviewed text.
- Record which account plans were verified, what ran with the laptop off, the dates and results of backup/restore, and whether any action consumed a billable allowance. Reopen the deferred content reviews when the live rehearsal passes.
