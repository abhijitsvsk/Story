"""Run the approved, bounded free-model screen and advance editorially qualified openings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
from urllib.error import HTTPError, URLError

from scripts.compare_serial_models import EPISODES, fetch, generate, grounding_issues, run_series, valid_canonical
from story.config import get_api_key_status

GROQ = ("groq", "https://api.groq.com/openai/v1", ("qwen/qwen3.8-27b", "openai/gpt-oss-120b"))
ZAI = ("zai", "https://api.z.ai/api/paas/v4", ("glm-4.5-flash", "glm-4.7-flash"))
OPENROUTER = (
    "openrouter", "https://openrouter.ai/api/v1",
    ("google/gemma-4-26b-a4b-it:free", "liquid/lfm-3-1.7b:free", "nvidia/nemotron-3.5-super-vl:free"),
)
FATAL_SCOPE = {"http_401", "http_403", "http_429", "billing_blocked"}


def blocks_group(result):
    return result["status"] in FATAL_SCOPE and result.get("rate_limit_scope") != "upstream"


def preflight():
    get_api_key_status()
    routes, notes = [], {}
    for provider, base, wanted in (GROQ, ZAI, OPENROUTER):
        key = os.environ.get(f"{provider.upper()}_API_KEY")
        if not key:
            notes[provider] = "missing credentials"
            continue
        if provider == "zai":
            # These exact public API model IDs are listed as Free in all columns of Z.ai's pricing table.
            routes.extend((provider, model, base) for model in wanted)
            continue
        try:
            models = {row["id"]: row for row in fetch(
                f"{base}/models", key=key if provider == "groq" else None
            )["data"]}
        except (HTTPError, URLError, OSError) as error:
            notes[provider] = f"catalog unavailable ({getattr(error, 'code', 'network error')})"
            continue
        for model in wanted:
            row = models.get(model)
            if row is None:
                notes[model] = "not in current catalog"
                continue
            if provider == "openrouter":
                pricing = row.get("pricing", {})
                if not (model.endswith(":free") and {"prompt", "completion"} <= pricing.keys() and all(
                    float(pricing.get(field, "0")) == 0 for field in ("prompt", "completion", "request")
                )):
                    notes[model] = "free pricing not established"
                    continue
            routes.append((provider, model, base))
    return routes, notes


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def screen_one(route, label, destination):
    result = generate(route, {
        **EPISODES[0], "previous_episode": None,
        "shape": {"title": "string", "body": "60 to 110 words", "evidence_ids": "list of supplied IDs"},
    }, max_tokens=1800)
    if result["status"] == "received":
        result["status"] = "complete" if valid_canonical(result["output"], EPISODES[0]) else "invalid_canonical"
        if result["status"] == "complete" and (issues := grounding_issues(result["output"], EPISODES[0])):
            result.update(status="unsupported_details", grounding_issues=issues)
    write(destination / f"{label}-screen.json", result)
    print(f"{label}: {result['status']}", flush=True)
    return result


def screen(destination, routes, notes):
    destination.mkdir(exist_ok=False, parents=True)
    labeled = dict(zip((f"Candidate {chr(65 + index)}" for index in range(len(routes))),
                       random.sample(routes, len(routes))))
    write(destination / "blind_mapping.json", labeled)
    write(destination / "preflight.json", notes)
    write(destination / "fixture.json", EPISODES)
    print(f"Results: {destination}", flush=True)

    def provider_group(provider):
        blocked = False
        for label, route in labeled.items():
            if route[0] != provider:
                continue
            if blocked:
                write(destination / f"{label}-screen.json", {"status": "shared_route_blocked"})
                print(f"{label}: shared_route_blocked", flush=True)
            else:
                blocked = blocks_group(screen_one(route, label, destination))

    providers = sorted({route[0] for route in routes})
    if providers:
        with ThreadPoolExecutor(max_workers=len(providers)) as workers:
            list(workers.map(provider_group, providers))


def resume_screen(destination, routes):
    labeled = read(destination / "blind_mapping.json")
    waiting = {}
    for label, route in labeled.items():
        path = destination / f"{label}-screen.json"
        if tuple(route) in routes and read(path)["status"] == "shared_route_blocked":
            waiting.setdefault(route[0], []).append((label, route, path))

    def provider_group(tasks):
        for label, route, path in tasks:
            write(path, {"status": "attempt_in_progress"})
            if blocks_group(screen_one(route, label, destination)):
                break

    if waiting:
        with ThreadPoolExecutor(max_workers=len(waiting)) as workers:
            list(workers.map(provider_group, waiting.values()))


def advance(destination, routes, labels):
    labeled = read(destination / "blind_mapping.json")
    approved = {}
    if not 1 <= len(set(labels)) == len(labels) <= 3:
        raise SystemExit("Select one to three distinct opening drafts that passed editorial review.")
    for label in labels:
        route = tuple(labeled[label])
        opening = read(destination / f"{label}-screen.json")
        if route not in routes or opening["status"] != "complete" or (destination / f"{label}.json").exists():
            raise SystemExit(f"{label} is ineligible or has already advanced.")
        approved[label] = (route, opening)

    def provider_group(provider):
        for label, (route, opening) in approved.items():
            if route[0] == provider:
                run_series(route, label, destination, opening=opening)

    providers = sorted({route[0] for route, _ in approved.values()})
    with ThreadPoolExecutor(max_workers=len(providers)) as workers:
        list(workers.map(provider_group, providers))


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--advance", type=Path)
    modes.add_argument("--resume-screen", type=Path)
    parser.add_argument("--finalist", action="append", default=[])
    args = parser.parse_args()
    if os.environ.get("STORY_APPROVED_SYNTHETIC_FREE_RUN") != "groq-free-and-exact-zero-price":
        raise SystemExit("This run requires approval for synthetic tests and confirmation that Groq is Free.")
    routes, notes = preflight()
    if args.advance:
        advance(args.advance, routes, args.finalist)
    elif args.resume_screen:
        resume_screen(args.resume_screen, routes)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        screen(Path("data") / f"staged_comparison_{stamp}", routes, notes)


if __name__ == "__main__":
    main()
