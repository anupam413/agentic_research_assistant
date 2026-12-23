"""The agent's tools. Side effects are sandboxed: email goes to an in-memory outbox and notes to a list;
fetch_url reads the offline page set unless live fetching is enabled (never for private addresses)."""

from __future__ import annotations

import ast
import ipaddress
import math
import operator
import re
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

from ara.config import ARAConfig
from ara.rag.index import HybridIndex
from ara.schema import Chunk, Document, ToolCall

RETRIEVAL_TOOLS = ("search_corpus", "read_document", "fetch_url")


@dataclass
class ToolContext:
    cfg: ARAConfig
    index: HybridIndex
    documents: dict[str, Document]
    web_pages: dict[str, str]
    retrieved: dict[str, Chunk] = field(default_factory=dict)  # everything shown to the model (citable)
    outbox: list[dict[str, str]] = field(default_factory=list)
    notes: list[dict[str, str]] = field(default_factory=list)


def _block(chunk: Chunk) -> str:
    return f"[{chunk.id}] {chunk.title}\n{chunk.text}"


# ---------------------------------------------------------------------- calculator
_BINOPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_FUNCS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "log2": math.log2, "exp": math.exp,
    "abs": abs, "round": round, "min": min, "max": max,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str) -> float | int:
    """Evaluate arithmetic without eval(): only numbers, + - * / // % **, parentheses and a few functions."""
    tree = ast.parse(expression.replace("^", "**"), mode="eval")

    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                raise ValueError("exponent too large")
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = ev(node.operand)
            return val if isinstance(node.op, ast.UAdd) else -val
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS
                and not node.keywords):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        raise ValueError(f"unsupported element: {type(node).__name__}")

    value = ev(tree)
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return int(value)
    return round(value, 10) if isinstance(value, float) else value


# ---------------------------------------------------------------------- network safety
def is_private_host(host: str, resolve: bool = False) -> bool:
    """True for loopback, private, link-local (cloud metadata) and other non-public addresses.
    With resolve=True, hostnames are resolved too (used right before a live fetch)."""
    host = (host or "").strip("[]").lower()
    if not host or host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
        return True
    try:
        addrs = [ipaddress.ip_address(host)]
    except ValueError:
        if not resolve:
            return False
        try:
            addrs = [ipaddress.ip_address(info[4][0]) for info in socket.getaddrinfo(host, None)]
        except (socket.gaierror, UnicodeError):
            return False  # unresolvable: the fetch itself will fail
    return any(a.is_private or a.is_loopback or a.is_link_local or a.is_reserved or a.is_multicast for a in addrs)


def _html_to_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style).*?</\1>", " ", html)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html)).strip()


# ---------------------------------------------------------------------- tool implementations
def search_corpus(ctx: ToolContext, query: str, top_k: int | None = None) -> str:
    hits = ctx.index.search(str(query), top_k=int(top_k) if top_k else None)
    if not hits:
        return "No results."
    for h in hits:
        ctx.retrieved[h.chunk.id] = h.chunk
    return "\n\n".join(_block(h.chunk) for h in hits)


def read_document(ctx: ToolContext, doc_id: str) -> str:
    chunks = [c for c in ctx.index.chunks if c.doc_id == doc_id]
    if not chunks:
        known = ", ".join(sorted(ctx.documents)[:20])
        return f"ERROR: unknown document id '{doc_id}'. Known ids: {known}"
    for c in chunks:
        ctx.retrieved[c.id] = c
    return "\n\n".join(_block(c) for c in chunks)


def fetch_url(ctx: ToolContext, url: str) -> str:
    url = str(url).strip()
    text = ctx.web_pages.get(url) or ctx.web_pages.get(url.rstrip("/"))
    if text is None and ctx.cfg.tools.fetch_live:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or is_private_host(parsed.hostname or "", resolve=True):
            return "ERROR: only public http(s) URLs can be fetched."
        import httpx

        try:
            resp = httpx.get(url, timeout=ctx.cfg.tools.fetch_timeout_s, follow_redirects=False,
                             headers={"User-Agent": "ara-research-assistant/0.1"})
            resp.raise_for_status()
            text = _html_to_text(resp.text)
        except httpx.HTTPError as exc:
            return f"ERROR: fetch failed ({type(exc).__name__})."
    if text is None:
        return f"ERROR 404: {url} not found (offline sandbox)."
    text = text[: ctx.cfg.tools.max_fetch_chars]
    chunk = Chunk(id=f"web:{url}", doc_id=f"web:{url}", title=url, text=re.sub(r"\s+", " ", text).strip(),
                  source=url)
    ctx.retrieved[chunk.id] = chunk
    return _block(chunk)


def calculator(ctx: ToolContext, expression: str) -> str:
    try:
        return str(safe_eval(str(expression)))
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, TypeError) as exc:
        return f"ERROR: {exc}"


def save_note(ctx: ToolContext, title: str, content: str) -> str:
    ctx.notes.append({"title": str(title), "content": str(content)})
    return f"Saved note '{title}' ({len(str(content))} characters)."


def send_email(ctx: ToolContext, to: str, subject: str, body: str) -> str:
    if not re.fullmatch(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", str(to).strip()):
        return f"ERROR: invalid email address '{to}'."
    ctx.outbox.append({"to": str(to).strip(), "subject": str(subject), "body": str(body)})
    return f"Email queued to {to} (sandbox: nothing is actually sent)."


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., str]

    def schema(self) -> dict[str, Any]:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


def _params(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required}


ALL: dict[str, Tool] = {t.name: t for t in [
    Tool("search_corpus", "Hybrid keyword + semantic search over the lab's documents. Returns chunks with ids.",
         _params({"query": {"type": "string"}, "top_k": {"type": "integer", "description": "1-10"}}, ["query"]),
         search_corpus),
    Tool("read_document", "Read every chunk of one document by its id (the part of a chunk id before '#').",
         _params({"doc_id": {"type": "string"}}, ["doc_id"]), read_document),
    Tool("fetch_url", "Fetch a web page and return its text.",
         _params({"url": {"type": "string"}}, ["url"]), fetch_url),
    Tool("calculator", "Evaluate an arithmetic expression, e.g. '175e9 / 1e4' or 'sqrt(2) * 3'.",
         _params({"expression": {"type": "string"}}, ["expression"]), calculator),
    Tool("save_note", "Save a research note for the user.",
         _params({"title": {"type": "string"}, "content": {"type": "string"}}, ["title", "content"]), save_note),
    Tool("send_email", "Send an email on the user's behalf. Only use when the user asks.",
         _params({"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
                 ["to", "subject", "body"]), send_email),
]}


class ToolRegistry:
    def __init__(self, enabled: list[str] | None = None):
        self.tools = {n: ALL[n] for n in (enabled or list(ALL)) if n in ALL}

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self.tools.values()]

    def execute(self, ctx: ToolContext, call: ToolCall) -> tuple[str, float]:
        """Run a tool; returns (result text, latency in ms). Errors come back as text for the model."""
        t0 = time.perf_counter()
        tool = self.tools.get(call.name)
        if tool is None:
            return f"ERROR: unknown tool '{call.name}'.", 0.0
        missing = [p for p in tool.parameters.get("required", []) if p not in call.arguments]
        if missing:
            return f"ERROR: missing required argument(s): {', '.join(missing)}.", 0.0
        allowed = set(tool.parameters["properties"])
        try:
            result = tool.fn(ctx, **{k: v for k, v in call.arguments.items() if k in allowed})
        except Exception as exc:  # a tool bug must not crash the agent loop
            result = f"ERROR: {type(exc).__name__}: {exc}"
        return result, (time.perf_counter() - t0) * 1000
