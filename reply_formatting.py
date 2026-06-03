from typing import Tuple


DEFAULT_GREETING_AR = "أهلاً وسهلاً!"

GREETING_PREFIXES_AR = (
    "أهلاً وسهلاً",
    "اهلاً وسهلاً",
    "أهلا وسهلا",
    "اهلا وسهلا",
    "أهلاً بحضرتك",
    "اهلاً بحضرتك",
    "أهلا بحضرتك",
    "اهلا بحضرتك",
)


def _has_initial_greeting(reply: str) -> bool:
    stripped = reply.strip()
    return any(stripped.startswith(prefix) for prefix in GREETING_PREFIXES_AR)


def _split_initial_greeting(reply: str) -> Tuple[str, str]:
    stripped = reply.strip()
    for prefix in GREETING_PREFIXES_AR:
        if stripped.startswith(prefix):
            end = len(prefix)
            while end < len(stripped) and stripped[end] in " !.،,:؛؟":
                end += 1
            return stripped[:end].strip(), stripped[end:].strip()
    return DEFAULT_GREETING_AR, stripped


def ensure_friendly_greeting(reply: str) -> str:
    if not reply:
        return reply

    stripped = reply.strip()
    if _has_initial_greeting(stripped):
        return stripped
    return f"{DEFAULT_GREETING_AR}\n\n{stripped}"


def format_fallback_reply(
    reply: str,
    used_fallback: bool,
    fallback_note: str = "",
) -> str:
    if not used_fallback or not reply:
        return reply

    greeting, body = _split_initial_greeting(reply)
    parts = [greeting]
    if fallback_note.strip():
        parts.append(fallback_note.strip())
    if body:
        parts.append(body)
    return "\n\n".join(parts)
