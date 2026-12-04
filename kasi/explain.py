"""Explainable compilation: type/provenance reports and an HTML speed map."""

from __future__ import annotations

import html
import json
from dataclasses import asdict, dataclass


@dataclass
class ExprInfo:
    line: int
    col: int
    type: str
    native: bool
    reason: str
    node: str
    degraded: bool = False

    def kind(self) -> str:
        """Colour class: native (green), dynamic (amber), degraded (red)."""
        if self.degraded:
            return "degraded"
        return "native" if self.native else "dynamic"


def text_report(source: str, infos: list[ExprInfo]) -> str:
    """Human-readable per-line type listing (used by `kasi types`)."""
    lines = source.splitlines()
    by_line: dict[int, list[ExprInfo]] = {}
    for info in infos:
        by_line.setdefault(info.line, []).append(info)
    out: list[str] = []
    for number, text in enumerate(lines, 1):
        entries = by_line.get(number, [])
        if not entries:
            out.append(f"{number:4}: {text}")
            continue
        summary = ", ".join(f"{e.node}: {e.type} [{e.reason}]" for e in entries)
        out.append(f"{number:4}: {text}    # {summary}")
    return "\n".join(out) + "\n"


def json_report(infos: list[ExprInfo]) -> str:
    """Machine-readable provenance listing (used by `kasi types --json`)."""
    return json.dumps([asdict(info) for info in infos], indent=2) + "\n"


def html_report(
    source: str,
    infos: list[ExprInfo],
    warnings: list[str],
    title: str = "KASI speed map",
) -> str:
    """Return a self-contained HTML page colour-coding native vs dynamic code."""
    lines = source.splitlines() or [""]
    by_line: dict[int, list[ExprInfo]] = {}
    for info in infos:
        by_line.setdefault(info.line, []).append(info)

    rendered: list[str] = []
    for number, text in enumerate(lines, 1):
        entries = by_line.get(number, [])
        if not entries:
            rendered.append(
                f'<span class="ln">{number:4}</span>  <code>{html.escape(text)}</code>'
            )
            continue
        # Build a character-level class map so multiple expressions per line
        # keep their own colour and tooltip.
        text_len = len(text)
        kinds = ["plain"] * text_len
        tips: list[str | None] = [None] * text_len
        for info in entries:
            start = max(info.col, 0)
            end = min(start + max(len(info.node), 1), text_len)
            kind = info.kind()
            for pos in range(start, end):
                kinds[pos] = kind
                tips[pos] = f"{info.node}: {info.type} — {info.reason}"
        pieces: list[str] = []
        pos = 0
        while pos < text_len:
            end = pos + 1
            while end < text_len and kinds[end] == kinds[pos] and tips[end] == tips[pos]:
                end += 1
            chunk = html.escape(text[pos:end])
            tip = tips[pos]
            if tip:
                pieces.append(
                    f'<span class="{kinds[pos]}" title="{html.escape(tip, quote=True)}">{chunk}</span>'
                )
            else:
                pieces.append(f'<span class="{kinds[pos]}">{chunk}</span>')
            pos = end
        if text_len == 0:
            pieces.append("")
        rendered.append(
            f'<span class="ln">{number:4}</span>  <code>{"".join(pieces)}</code>'
        )

    warning_rows = "".join(
        f"<li>{html.escape(w)}</li>" for w in warnings
    ) or "<li>None</li>"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
body {{ background: #0f1419; color: #e6e6e6; font-family: ui-monospace, Consolas, monospace; margin: 2rem; }}
h1 {{ font-family: system-ui, sans-serif; font-size: 1.2rem; }}
code {{ white-space: pre; font-size: 14px; }}
.ln {{ color: #56606b; user-select: none; }}
.native {{ background: rgba(46, 160, 67, .22); border-bottom: 1px solid #2ea043; }}
.dynamic {{ background: rgba(210, 153, 34, .22); border-bottom: 1px solid #d29922; }}
.degraded {{ background: rgba(248, 81, 73, .22); border-bottom: 1px solid #f85149; }}
.plain {{ color: #e6e6e6; }}
.legend {{ margin: 1rem 0; font-family: system-ui, sans-serif; font-size: 13px; }}
.swatch {{ display: inline-block; width: 12px; height: 12px; margin-right: 4px; vertical-align: middle; }}
ul {{ font-family: system-ui, sans-serif; font-size: 13px; color: #8b949e; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<div class="legend">
<span class="swatch native"></span> native
&nbsp;&nbsp;
<span class="swatch dynamic"></span> dynamic
&nbsp;&nbsp;
<span class="swatch degraded"></span> degraded
&nbsp;&nbsp;hover for inferred type and rule
</div>
<pre>
{chr(10).join(rendered)}
</pre>
<h1>Warnings</h1>
<ul>{warning_rows}</ul>
</body>
</html>
"""
