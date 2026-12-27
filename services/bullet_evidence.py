"""Only the achievement field is evidence. Prefer rejecting a risky edit."""
import re
import unicodedata
from collections import Counter

_TOKEN = re.compile(r"[₹£$€]?\d+(?:[.,]\d+)*(?:[%+]|[xX]\b)?|[^\W\d_]+|[₹£$€%+<>=~-]", re.UNICODE)
_METRIC = re.compile(r"\d|[₹£$€%+<>=~]|^(?:one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|lakh|crore|double|triple)$")
_STYLE = frozenset("a an the i my our in for of on at to and with by as".split())
_RISK = re.compile(r"\b(?:not|never|no|without|failed|target(?:ed)?|planned|proposed|aimed|estimated|approximately|about|up to|less than|more than|nearly|assisted|helped|supported)\b|n't\b")
_PLACEHOLDER = re.compile(r"\b(?:x+|tbd|n/?a|placeholder)\b|\[[^\]]*\]|_{2,}", re.I)

def _tokens(text):
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())

def _anchors(tokens):
    words = [t for t in tokens if t not in _STYLE]
    return Counter(tuple(words[max(i-1, 0):i+2]) for i, t in enumerate(words) if _METRIC.search(t))

def grounded(text, source, limit):
    if not isinstance(text, str) or len(text) > limit or len(text.splitlines()) != 1 or _PLACEHOLDER.search(text):
        return False
    src, dest = _tokens(source), _tokens(text)
    if not any(t.isalpha() and t not in _STYLE for t in dest):
        return False
    # Require literal preservation of qualifications, including negation.
    if _RISK.search(source.casefold()) and src != dest:
        return False
    if Counter(t for t in dest if t not in _STYLE) - Counter(src):
        return False
    # A true number moved to a different metric can be just as misleading.
    return _anchors(dest) == _anchors(src)

def safe_options(items, source, limit, count=3):
    options, seen = [], set()
    for item in items if isinstance(items, list) else []:
        text = item.get("text") if isinstance(item, dict) else None
        if not isinstance(text, str):
            continue
        text = text.strip().rstrip(".")
        if text.casefold() in seen or not grounded(text, source, limit):
            continue
        seen.add(text.casefold())
        options.append(dict(text=text, chars=len(text), rationale="Check that the wording still reflects your role."))
        if len(options) == count:
            break
    return options


# A suggested metric is an explicit insert, never part of the verified source.
# Stripping inserts must yield a usable, grounded line. No free-form AI rationale.
_INSERT = re.compile(r"\[\[([₹$€£]?\d+(?:,\d{3})*(?:\.\d+)?(?:%|\+|x)?)\]\]")


def point_options(items, source, limit, count):
    out, seen = [], set()
    for item in items if isinstance(items, list) else []:
        raw = item.get("text") if isinstance(item, dict) else None
        if not isinstance(raw, str) or "\n" in raw or "\r" in raw:
            continue
        raw = raw.strip().rstrip(".")
        examples = _INSERT.findall(raw)
        plain = " ".join(_INSERT.sub("", raw).split())
        text = " ".join(_INSERT.sub(r"\1", raw).split())
        if not grounded(plain, source, limit) or "[" in text or "]" in text:
            continue
        if examples:
            if len(examples) > 3 or _RISK.search(source.casefold()):
                continue
            # Reject examples attached to existing numbers or replacing known ones.
            if any(re.match(r"\s*[\d%+]", raw[m.end():]) or re.search(r"[\d%+]\s*$", raw[:m.start()])
                   for m in _INSERT.finditer(raw)):
                continue
            if _anchors(_tokens(source)) != _anchors(_tokens(plain)):
                continue
        if len(text) > limit:
            text, examples = plain, []
        if text.casefold() in seen:
            continue
        seen.add(text.casefold())
        if len(examples) == 1:
            note = (f"I added {examples[0]} as an example because your description left this figure out. "
                    "Replace it with your actual number or remove it before using this on your CV.")
        elif examples:
            note = ("I added " + ", ".join(examples) + " as examples because your description left these figures out. "
                    "Replace them with your actual numbers or remove them before using this on your CV.")
        else:
            note = "Check the wording and your role before using this on your CV."
        out.append(dict(text=text, chars=len(text), rationale=note, without_examples=plain if examples else None))
        if len(out) == count:
            break
    return out
