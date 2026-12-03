"""Tool clients (owned by B): how agents reach the planner/verifier tools.

All implement `call(name, args) -> dict` returning the tool's JSON result, or
{"error": {"code": ..., "message": ...}} (contracts.md section 4). They never raise
for a bad tool call; a bad call is data the agent can react to.

  InProcessToolClient : calls backend.tools directly (fast, for tests and big evaluations)
  StubToolClient      : calls backend.stub_server (canned data, one scenario)
  MCPToolClient       : the real thing, over stdio, via the official `mcp` SDK
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from typing import Any, Optional

from agents.config import PROJECT_ROOT

TOOL_NAMES = ("get_scenario", "plan_astar", "plan_dijkstra", "plan_floyd_warshall", "plan_prm", "plan_rrt",
              "recommend_planner", "verify_path", "compare_paths", "get_result")


def _error(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}}


class ToolClient:
    def call(self, name: str, args: Optional[dict] = None) -> dict:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _FunctionToolClient(ToolClient):
    """Shared dispatch for clients that call plain Python functions."""

    def _functions(self) -> dict:  # name -> callable(**args)
        raise NotImplementedError

    def call(self, name: str, args: Optional[dict] = None) -> dict:
        fn = self._functions().get(name)
        if fn is None:
            return _error("INVALID_ARGUMENT", f"Unknown tool {name!r}. Available: {', '.join(TOOL_NAMES)}")
        args = dict(args or {})
        if "store" in args:
            return _error("INVALID_ARGUMENT", "Unexpected argument 'store'")
        try:
            return fn(**args)
        except TypeError as exc:  # wrong or missing argument names
            return _error("INVALID_ARGUMENT", f"Bad arguments for {name}: {exc}")
        except Exception as exc:  # noqa: BLE001  (a tool bug must not kill the run)
            return _error("INTERNAL", f"{type(exc).__name__}: {exc}")


class InProcessToolClient(_FunctionToolClient):
    def __init__(self, store: Any = None) -> None:
        from backend import tools
        from backend.store import ResultStore

        self.store = store if store is not None else ResultStore()
        self._tools = tools

    def _functions(self) -> dict:
        import functools

        return {n: functools.partial(getattr(self._tools, n), store=self.store) for n in TOOL_NAMES}


class StubToolClient(_FunctionToolClient):
    def __init__(self) -> None:
        from backend import stub_server

        self._stub = stub_server

    def _functions(self) -> dict:
        return {n: getattr(self._stub, n) for n in TOOL_NAMES if hasattr(self._stub, n)}  # the stub only has the original tools


# --------------------------------------------------------------------------- #
# MCP over stdio
# --------------------------------------------------------------------------- #
def extract_payload(result: Any) -> dict:
    """Turn an MCP CallToolResult into the tool's dict. Tolerates SDK/version differences."""
    texts = [getattr(b, "text", None) for b in (getattr(result, "content", None) or [])]
    texts = [t for t in texts if isinstance(t, str)]
    if getattr(result, "isError", False):
        return _error("INTERNAL", texts[0] if texts else "MCP tool call failed")
    structured = getattr(result, "structuredContent", None)
    if structured is None:
        structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        if set(structured) == {"result"} and isinstance(structured["result"], dict):
            return structured["result"]
        return structured
    for t in texts:
        try:
            value = json.loads(t)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return _error("INTERNAL", "MCP result had no JSON object payload")


class MCPToolClient(ToolClient):
    """Persistent stdio session to `python -m backend.mcp_server`, with a synchronous facade.

    A background thread owns an asyncio loop and the MCP session, so LangGraph nodes (sync)
    can call tools with a plain function call. Requires `pip install mcp` (and fastmcp or the
    SDK's FastMCP on the server side).
    """

    def __init__(self, command: Optional[str] = None, args: Optional[list[str]] = None,
                 timeout_s: float = 60.0, startup_timeout_s: float = 30.0) -> None:
        self._command = command or sys.executable
        self._args = args if args is not None else ["-u", "-m", "backend.mcp_server"]
        self._timeout = timeout_s
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-client-loop", daemon=True)
        self._thread.start()
        self._stack = None
        self._session = None
        self._closed = False
        try:
            self._run(self._connect(), startup_timeout_s)
        except BaseException:
            self.close()
            raise

    def _run(self, coro, timeout: float):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    async def _connect(self) -> None:
        from contextlib import AsyncExitStack

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(PROJECT_ROOT), os.environ.get("PYTHONPATH", "")]))}
        params = StdioServerParameters(command=self._command, args=self._args, env=env, cwd=PROJECT_ROOT)
        self._stack = AsyncExitStack()
        read, write = await self._stack.enter_async_context(stdio_client(params))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._session.initialize()

    async def _call(self, name: str, args: dict) -> dict:
        return extract_payload(await self._session.call_tool(name, args))

    def call(self, name: str, args: Optional[dict] = None) -> dict:
        if self._closed:
            return _error("INTERNAL", "MCP client is closed")
        if name not in TOOL_NAMES:
            return _error("INVALID_ARGUMENT", f"Unknown tool {name!r}. Available: {', '.join(TOOL_NAMES)}")
        try:
            return self._run(self._call(name, dict(args or {})), self._timeout)
        except Exception as exc:  # noqa: BLE001
            return _error("INTERNAL", f"MCP call failed: {type(exc).__name__}: {exc}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._stack is not None:
                self._run(self._stack.aclose(), 10)
        except Exception:  # noqa: BLE001
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)


def make_tool_client(kind: str) -> ToolClient:
    if kind == "inprocess":
        return InProcessToolClient()
    if kind == "stub":
        return StubToolClient()
    if kind == "mcp":
        return MCPToolClient()
    raise ValueError(f"unknown tool backend {kind!r}")
