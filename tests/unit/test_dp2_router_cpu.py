"""CPU unit tests for tools/dp2_prefix_router.py prefix affinity, spill scaling, and image scanning."""

from __future__ import annotations

import json

import pytest

aiohttp = pytest.importorskip("aiohttp")
import dp2_prefix_router as dpr  # noqa: E402


def _make_router(**kwargs) -> dpr.PrefixDP2Router:
    return dpr.PrefixDP2Router(
        backends=["http://127.0.0.1:8011", "http://127.0.0.1:8012"],
        **kwargs,
    )


def test_scan_text_and_images_ignores_base64_blob_bytes() -> None:
    fake_b64 = "data:image/png;base64," + ("A" * 200_000)
    payload = {
        "messages": [
            {"role": "system", "content": "You are a coding assistant."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": fake_b64}},
                    {"type": "text", "text": "Describe this diagram."},
                ],
            },
        ]
    }
    text_bytes, img_count = dpr._scan_text_and_images(payload)
    assert img_count == 1
    assert text_bytes < 512, f"Base64 blob leaked into text_bytes={text_bytes}"


def test_distinct_agents_with_shared_system_prompt_split_across_replicas() -> None:
    router = _make_router()
    sys_msg = {"role": "system", "content": "Shared world instructions for all agents."}

    agent_a_r1 = {
        "messages": [sys_msg, {"role": "user", "content": "Agent q01: claim sector west."}]
    }
    agent_b_r1 = {
        "messages": [sys_msg, {"role": "user", "content": "Agent q02: claim sector east."}]
    }

    idx_a, hit_a = router._choose_backend("/v1/chat/completions", b"{}", agent_a_r1, 200)
    idx_b, hit_b = router._choose_backend("/v1/chat/completions", b"{}", agent_b_r1, 200)
    assert not hit_a and not hit_b
    assert idx_a != idx_b, "Distinct agents sharing only system prompt must split across DP0/DP1"

    # Turn 2 for Agent A (appends assistant + tool messages) must hit Agent A's replica
    agent_a_r2 = {
        "messages": agent_a_r1["messages"]
        + [
            {"role": "assistant", "content": "Calling read_board."},
            {"role": "tool", "content": '{"zones": []}'},
        ]
    }
    idx_a2, hit_a2 = router._choose_backend("/v1/chat/completions", b"{}", agent_a_r2, 400)
    assert hit_a2 is True
    assert idx_a2 == idx_a

    # Turn 3 even after pruning/modifying an image in messages[1] still hits via msgs[2:4] anchor
    agent_a_r3_pruned = {
        "messages": [
            sys_msg,
            {"role": "user", "content": "[image stripped to save context]"},
            agent_a_r2["messages"][2],
            agent_a_r2["messages"][3],
            {"role": "assistant", "content": "Claiming zone."},
        ]
    }
    idx_a3, hit_a3 = router._choose_backend("/v1/chat/completions", b"{}", agent_a_r3_pruned, 600)
    assert hit_a3 is True
    assert idx_a3 == idx_a


def test_long_context_prefix_resists_spill_longer_than_short_prompt() -> None:
    router = _make_router(spill_delta=4, spill_long_delta=8, long_text_bytes=32768)
    convo = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "session-42 initial prompt"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "next turn"},
        ]
    }
    pref, _ = router._choose_backend("/v1/chat/completions", b"{}", convo, 1024)
    other = 1 - pref

    # Skew load by +5 on preferred replica:
    # - Short prompt (spill_delta=4) should spill to `other`
    # - Long prompt (>=32 KiB, spill_long_delta=8) should stick to `pref` to avoid cold prefill
    router.in_flight[pref] = 5
    router.in_flight[other] = 0

    idx_short, hit_short = router._choose_backend("/v1/chat/completions", b"{}", convo, 1024)
    assert idx_short == other and hit_short is False

    # Re-pin convo on `pref` with fresh load, then test long context at delta=+5
    router.in_flight = [0, 0]
    router._record_keys(router._extract_prefix_keys("/v1/chat/completions", convo)[1], pref, 1e9)
    router.in_flight[pref] = 5
    router.in_flight[other] = 0
    idx_long, hit_long = router._choose_backend("/v1/chat/completions", b"{}", convo, 65536)
    assert idx_long == pref and hit_long is True


def test_unhealthy_backend_failover_and_all_down() -> None:
    router = _make_router()
    router.healthy = [False, True]
    idx, hit = router._choose_backend(
        "/v1/chat/completions",
        json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode(),
        {"messages": [{"role": "user", "content": "hi"}]},
        16,
    )
    assert idx == 1 and hit is False

    router.healthy = [False, False]
    idx2, _ = router._choose_backend("/v1/chat/completions", b"{}", {}, 0)
    assert idx2 == -1
