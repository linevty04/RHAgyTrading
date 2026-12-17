#!/usr/bin/env python3
"""
Bridge to headlinefeed_client in Options_Trading_Campaign for parent engine.
Allows parent campaign (c:/Projects/Trading/engine) to utilize the unified
HeadlineFeedClient with shared quota management and caching.
"""

import os
import sys
import importlib.util

_CAMPAIGN_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TARGET_PATH = os.path.join(_CAMPAIGN_ROOT, "Options_Trading_Campaign", "headlinefeed_client.py")

spec = importlib.util.spec_from_file_location("headlinefeed_client_core", _TARGET_PATH)
if spec and spec.loader:
    _mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = _mod
    spec.loader.exec_module(_mod)
    HeadlineFeedClient = _mod.HeadlineFeedClient
    HeadlineFeedQuotaManager = _mod.HeadlineFeedQuotaManager
    HeadlineItem = _mod.HeadlineItem
    normalize_headlinefeed_source = _mod.normalize_headlinefeed_source
    TICKER_SEARCH_TERMS = _mod.TICKER_SEARCH_TERMS
    SLUG_DOMAIN_MAP = _mod.SLUG_DOMAIN_MAP
    DEFAULT_API_TOKEN = _mod.DEFAULT_API_TOKEN
else:
    raise ImportError(f"Could not load headlinefeed_client from {_TARGET_PATH}")

__all__ = [
    "HeadlineFeedClient",
    "HeadlineFeedQuotaManager",
    "HeadlineItem",
    "normalize_headlinefeed_source",
    "TICKER_SEARCH_TERMS",
    "SLUG_DOMAIN_MAP",
    "DEFAULT_API_TOKEN"
]
