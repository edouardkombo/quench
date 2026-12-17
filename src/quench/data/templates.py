from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from quench.errors import DataError

_PLACEHOLDER = re.compile(r"(?<!\{)\{([A-Za-z_][A-Za-z0-9_]*)\}(?!\})")


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """Chat prompt with ``{field}`` placeholders. Any other brace is left untouched."""

    system: str
    user: str

    def fields(self) -> set[str]:
        return set(_PLACEHOLDER.findall(self.user))

    def render(self, row: dict[str, Any]) -> list[dict[str, str]]:
        missing = self.fields() - row.keys()
        if missing:
            raise DataError(
                f"template needs column(s) {sorted(missing)} that the row does not have"
            )
        content = _PLACEHOLDER.sub(lambda m: str(row[m.group(1)]), self.user)
        messages = [{"role": "user", "content": content}]
        if self.system:
            messages.insert(0, {"role": "system", "content": self.system})
        return messages
