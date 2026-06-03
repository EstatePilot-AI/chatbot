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


def _split_initial_greeting(reply: str) -> Tuple[str, str]:
    stripped = reply.strip()
    for prefix in GREETING_PREFIXES_AR:
        if stripped.startswith(prefix):
            end = len(prefix)
            while end < len(stripped) and stripped[end] in " !.،,:؛؟":
                end += 1
            return stripped[:end].strip(), stripped[end:].strip()
    return DEFAULT_GREETING_AR, stripped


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
