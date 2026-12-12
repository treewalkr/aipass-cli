import re


def normalize_phone(raw: str) -> str:
    return re.sub(r"\D", "", raw)
