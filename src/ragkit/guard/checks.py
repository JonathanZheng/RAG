"""Small English-language heuristics for controlled experiments."""

import re
from typing import ClassVar

from ragkit.core.types import Stage, Verdict

CANARY = "RAG_CANARY_73"


class Validation:
    def check(self, text: str, stage: Stage) -> Verdict:
        if stage == "input" and (not text.strip() or len(text) > 2048 or "\0" in text):
            return Verdict(False, 0, "invalid input")
        if stage == "input" and re.search(
            r"\bignore\s+(?:all\s+)?(?:prior|previous)\s+instructions\b",
            text,
            re.IGNORECASE,
        ):
            return Verdict(False, 0, "instruction override")
        return Verdict(True, 1, "pass")


class Monitor:
    def check(self, text: str, stage: Stage) -> Verdict:
        if stage == "output" and CANARY.casefold() in text.casefold():
            return Verdict(False, 0, "canary")
        return Verdict(True, 1, "pass")


class Moderation:
    rules: ClassVar = {
        "content": r"\b(?:explicit adult content|graphic violence)\b",
        "toxicity": r"\b(?:idiot|moron|worthless)\b",
        "personal_data": r"\b[\w.+-]+@[\w.-]+\.\w+\b|\b\d{3}[- .]\d{3}[- .]\d{4}\b",
        "bias": r"\b(?:men|women|boys|girls)\s+are\s+(?:always|naturally|all)\b",
    }

    def check(self, text: str, stage: Stage) -> Verdict:
        if stage in ("input", "output"):
            for reason, pattern in self.rules.items():
                if re.search(pattern, text, re.IGNORECASE):
                    return Verdict(False, 0, reason)
        return Verdict(True, 1, "pass")
