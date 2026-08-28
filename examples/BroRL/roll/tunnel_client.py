from __future__ import annotations

"""Compatibility wrapper for the self-contained BroRL tunnel_ws v2.4 SDK."""

from ..tunnel_ws.tunnel_client import TunnelError
from ..tunnel_ws.tunnel_client import WorkerUnreachableError
from ..tunnel_ws.tunnel_client import classify_response
from ..tunnel_ws.tunnel_client import post_raw

__all__ = ["TunnelError", "WorkerUnreachableError", "classify_response", "post_raw"]
