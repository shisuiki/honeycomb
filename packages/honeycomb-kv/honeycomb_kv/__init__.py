"""Honeycomb 3-tier hybrid KV cache offloading plugin for 1Cat-vLLM.

Registers:
  - OffloadingSpec:  ``HoneycombTieredOffloadingSpec``
  - SecondaryTier:   ``honeycomb_flash_ring``
"""

from __future__ import annotations

import logging

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:
    logger = logging.getLogger(__name__)

_REGISTERED = False


def register() -> None:
    """Register Honeycomb offloading spec and Flash Ring secondary tier (idempotent)."""
    global _REGISTERED
    if _REGISTERED:
        return

    try:
        from vllm.v1.kv_offload.factory import OffloadingSpecFactory
        from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
    except Exception as exc:
        logger.debug("honeycomb_kv: vLLM kv_offload factories unavailable: %s", exc)
        return

    if "HoneycombTieredOffloadingSpec" not in OffloadingSpecFactory._registry:
        OffloadingSpecFactory.register_spec(
            "HoneycombTieredOffloadingSpec",
            "honeycomb_kv.offload_spec",
            "HoneycombTieredOffloadingSpec",
        )

    if "honeycomb_flash_ring" not in SecondaryTierFactory._registry:
        SecondaryTierFactory.register_tier(
            "honeycomb_flash_ring",
            "honeycomb_kv.flash_ring",
            "HoneycombFlashRingTier",
        )

    _REGISTERED = True
    logger.info(
        "honeycomb_kv: registered HoneycombTieredOffloadingSpec and "
        "honeycomb_flash_ring secondary tier"
    )
