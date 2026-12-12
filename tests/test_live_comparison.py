"""Offline checks for the bounded synthetic benchmark transport."""

from scripts.compare_serial_models import EPISODES, compact_platform_brief, generate, run_series


def test_gemini_only_sends_bounded_json_and_discards_thought_parts(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-test-value")
    requests = []

    def fake_fetch(url, *, key, key_header, body):
        requests.append(body)
        assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent"
        assert key_header == "x-goog-api-key" and key == "synthetic-test-value"
        assert "tools" not in body and "cachedContent" not in body
        return {
            "modelVersion": "gemini-3.1-flash-lite",
            "candidates": [{
                "content": {"parts": [
                    {"text": "This is not part of the output.", "thought": True},
                    {"text": '{"title":"Update","body":"A synthetic draft"}'},
                ]},
                "finishReason": "STOP",
            }],
        }

    monkeypatch.setattr("scripts.compare_serial_models.fetch", fake_fetch)
    route = ("gemini", "gemini-3.1-flash-lite", "https://generativelanguage.googleapis.com/v1beta")
    opening = generate(route, {**EPISODES[0], "previous_episode": None}, max_tokens=700)
    variant = generate(route, compact_platform_brief(1, "x", "Approved synthetic episode."), max_tokens=500)
    generate(route, compact_platform_brief(1, "reddit", "Approved synthetic episode."), max_tokens=500)
    assert opening["status"] == variant["status"] == "received"
    assert opening["model_version"] == variant["model_version"] == "gemini-3.1-flash-lite"
    assert variant["output"]["body"] == "A synthetic draft"
    first, second = [request["generationConfig"] for request in requests[:2]]
    assert first["responseMimeType"] == second["responseMimeType"] == "application/json"
    assert first["maxOutputTokens"] == 700 and second["maxOutputTokens"] == 500
    assert first["responseSchema"]["properties"]["evidence_ids"]["type"] == "ARRAY"
    assert second["responseSchema"]["properties"]["is_thread"]["type"] == "BOOLEAN"
    assert "title, body, and evidence_ids" in requests[0]["systemInstruction"]["parts"][0]["text"]
    reddit_instruction = requests[2]["systemInstruction"]["parts"][0]["text"]
    assert "100–160 words" in reddit_instruction
    assert "Approved synthetic episode." not in reddit_instruction


def test_second_fixture_uses_its_own_evidence_and_test_limits(monkeypatch, tmp_path):
    episode = {
        "focus": "Introduce a label preview for a seed swap.",
        "evidence": {"preview": "A screen preview showed the full label text."},
        "qualification": "Physical printing remains untested.",
    }
    seen = []

    def record_prompt(route, payload):
        seen.append(payload)
        return {"status": "received", "output": {
            "title": "Seed labels", "body": "A screen preview showed the full label text.", "is_thread": False,
        }}

    monkeypatch.setattr("scripts.compare_serial_models.generate", record_prompt)
    opening = {"status": "complete", "output": {"body": "A screen preview showed the full label text."}}
    results = run_series(("gemini", "synthetic", "https://example.org"), "holdout", tmp_path,
                         opening=opening, compact_briefs=True, episodes=(episode,))
    assert [prompt["platform"] for prompt in seen] == ["x", "reddit", "discord"]
    assert all(prompt["required_qualification"] == "Physical printing remains untested." for prompt in seen)
    assert all(set(prompt["allowed_facts"]) == {"preview"} for prompt in seen)
    assert {result["stage"]: result["status"] for result in results} == {
        "canonical": "complete", "x": "complete", "reddit": "editorial_length", "discord": "editorial_length",
    }
