"""Shared checks for agent-written JSON: evidence paths into profile.json and
specific (non-placeholder) reasons. Used by every validator."""
import re

PLACEHOLDER = re.compile(r"\b(default|standard (choice|practice|approach|method)|common practice|usual(ly)?|typical(ly)?|best practice|widely used|commonly used)\b", re.I)
MIN_REASON = 40


def resolve(doc, path):
    d = doc
    for k in path:
        if isinstance(d, dict) and k in d:
            d = d[k]
        elif isinstance(d, list) and isinstance(k, int) and 0 <= k < len(d):
            d = d[k]
        else:
            raise KeyError(k)
    return d


def same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(a - b) <= 1e-3 * max(1.0, abs(a), abs(b))
    return a == b


def check_reason(text, where, errors):
    if not isinstance(text, str) or len(text.strip()) < MIN_REASON:
        errors.append(f"{where}: needs a specific reason of at least {MIN_REASON} characters")
    elif PLACEHOLDER.search(text):
        errors.append(f"{where}: placeholder wording ({PLACEHOLDER.search(text).group(0)!r}) is not a reason; say what in the data makes it so")


def check_evidence(profile, evidence, where, errors, required=True):
    if not evidence:
        if required:
            errors.append(f"{where}: needs at least one evidence entry")
        return
    for i, e in enumerate(evidence):
        path = e.get("path") if isinstance(e, dict) else None
        if not isinstance(path, list) or not path:
            errors.append(f"{where}.evidence[{i}]: path must be a non-empty list of keys")
            continue
        try:
            actual = resolve(profile, path)
        except KeyError as k:
            errors.append(f"{where}.evidence[{i}]: path {path} does not exist in profile.json (missing key {k})")
            continue
        if "value" not in e:
            errors.append(f"{where}.evidence[{i}]: missing 'value'")
        elif not same(e["value"], actual):
            errors.append(f"{where}.evidence[{i}]: cites {e['value']!r} but profile.json has {actual!r} at {path}")
