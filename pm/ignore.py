"""Ignore file for scan: files and folders the library scan skips.

The file is <library>/<IGNORE_FILE> (default `.minerignore`; set IGNORE_FILE in
config.env to e.g. `.stignore` to reuse Syncthing's). Syntax follows Syncthing's
`.stignore`, which is close to `.gitignore`.

Supported: `//` comments, `/` anchoring to the folder root, `*` (within one
path segment), `**` (across segments), `?`, `[...]`, `!` exceptions, the
`(?i)` case-insensitive and `(?d)` prefixes. A pattern that matches a folder
also matches everything inside it. As in Syncthing, the first pattern that
matches decides. `#include` lines are not followed (a note is printed).
"""

from __future__ import annotations

import re
from pathlib import Path


def _glob_to_regex(glob: str) -> str:
    out, i = [], 0
    while i < len(glob):
        c = glob[i]
        if glob.startswith("**", i):
            out.append(".*")
            i += 2
            continue
        if c == "*":
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            j = glob.find("]", i)
            if j == -1:
                out.append(re.escape(c))
            else:
                out.append(glob[i : j + 1])
                i = j
        else:
            out.append(re.escape(c))
        i += 1
    return "".join(out)


class Ignore:
    def __init__(self, rules: list[tuple[re.Pattern, bool]]):
        self.rules = rules  # (regex, ignored?) in file order

    @classmethod
    def load(cls, root: Path, name: str = ".minerignore") -> "Ignore":
        f = root / name
        rules = []
        if not f.exists():
            return cls(rules)
        for raw in f.read_text("utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("//"):
                continue
            if line.startswith("#include"):
                print(f"{name}: '{line}' is not followed")
                continue
            keep = line.startswith("!")
            line = line[1:] if keep else line
            flags = 0
            while line.startswith(("(?i)", "(?d)")):
                if line.startswith("(?i)"):
                    flags |= re.IGNORECASE
                line = line[4:]
            anchored = line.startswith("/")
            body = _glob_to_regex(line.lstrip("/").rstrip("/"))
            # A matching folder also covers everything below it.
            rx = (r"^" if anchored else r"^(?:.*/)?") + body + r"(?:/.*)?$"
            rules.append((re.compile(rx, flags), not keep))
        return cls(rules)

    def ignored(self, rel: str) -> bool:
        """rel: path relative to the library root, '/'-separated."""
        for rx, ignore in self.rules:
            if rx.match(rel):
                return ignore
        return False
