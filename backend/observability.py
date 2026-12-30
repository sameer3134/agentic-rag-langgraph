"""Arize Phoenix observability setup for the agentic CRAG pipeline.

Phoenix runs as a standalone server (a separate container in compose). This
module exports to it via OTLP (PHOENIX_COLLECTOR_ENDPOINT, default
http://localhost:{PHOENIX_PORT}/v1/traces) and registers the LangChain
instrumentor so every LLM call and LangGraph node produces a named span.

If Phoenix is not running or its packages are unavailable, observability is
silently skipped and the app continues normally.
"""
from __future__ import annotations

import logging

from config import get_settings

_initialized: bool = False
logger = logging.getLogger(__name__)


def setup_observability() -> None:
    """Register Phoenix OTLP endpoint and LangChain instrumentor. Idempotent."""
    global _initialized
    if _initialized:
        return

    endpoint: str = get_settings().phoenix_collector_endpoint

    try:
        from phoenix.otel import register
        from openinference.instrumentation.langchain import LangChainInstrumentor

        # batch=True: export on a background thread (BatchSpanProcessor), not
        # the request thread (SimpleSpanProcessor, the default). Confirmed in
        # production: when Phoenix is briefly down, SimpleSpanProcessor's
        # synchronous retries-with-backoff on every span blocked request
        # threads long enough that even /healthz missed its health-check
        # window, and Render killed and restarted the *backend* — a tracing
        # outage taking down the app, contradicting "never breaks a request".
        register(project_name="crag-pipeline", endpoint=endpoint, batch=True)
        LangChainInstrumentor().instrument()
        logger.info("Phoenix tracing enabled, exporting to %s", endpoint)
    except Exception as exc:
        logger.warning("Observability unavailable — skipping Phoenix setup: %s", exc)

    _initialized = True
