"""Small inline SVG icons and brand marks, returned as data URIs for <img> tags.

Using <img src="data:image/svg+xml;base64,..."> keeps the artwork out of Streamlit's HTML sanitizer
and needs no network access.
"""
from __future__ import annotations

import base64

_STROKE = 'fill="none" stroke="{c}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"'

_PATHS = {
    # activity / pulse line
    "pulse": '<polyline points="3 12 7 12 9.5 5 14.5 19 17 12 21 12"/>',
    # file with text lines
    "document": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><polyline points="14 3 14 8 19 8"/><line x1="9" y1="13" x2="15" y2="13"/><line x1="9" y1="17" x2="13" y2="17"/>',
    # three connected nodes
    "graph": '<circle cx="6" cy="12" r="2.4"/><circle cx="18" cy="6" r="2.4"/><circle cx="18" cy="18" r="2.4"/><line x1="8.1" y1="10.9" x2="15.9" y2="7.1"/><line x1="8.1" y1="13.1" x2="15.9" y2="16.9"/>',
    "shield": '<path d="M12 3l7 3v5c0 4.4-2.9 8.2-7 9.5C7.9 19.2 5 15.4 5 11V6z"/><polyline points="9 12 11 14 15 10"/>',
}


def _data_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def icon_uri(name: str, color: str = "#0B7F83", size: int = 24) -> str:
    body = _PATHS[name]
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'{_STROKE.format(c=color)}>{body}</svg>'
    )
    return _data_uri(svg)


def logo_mark_uri(size: int = 36) -> str:
    """Blood-drop with a pulse line: the product mark."""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 48 48">'
        '<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#1D5FD1"/><stop offset="1" stop-color="#0FA3A3"/></linearGradient></defs>'
        '<path d="M24 4C24 4 9 20.5 9 30a15 15 0 0 0 30 0C39 20.5 24 4 24 4z" fill="url(#g)"/>'
        '<polyline points="13 31 19 31 22 24 26 37 29 31 35 31" fill="none" stroke="#fff" stroke-width="2.6" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    return _data_uri(svg)


def pulse_line_uri() -> str:
    """Wide ECG-style line used once, in the home hero."""
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="560" height="140" viewBox="0 0 560 140" fill="none">'
        '<path d="M0 78H120L146 78L170 30L206 118L236 54L258 78H330L352 78L378 14L418 126L448 62L470 78H560" '
        'stroke="#0FA3A3" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M0 78H120L146 78L170 30L206 118L236 54L258 78H330L352 78L378 14L418 126L448 62L470 78H560" '
        'stroke="#1D5FD1" stroke-opacity=".18" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )
    return _data_uri(svg)
