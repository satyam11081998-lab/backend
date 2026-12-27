"""Bounded incremental history. Never store duplicate transcript text."""
from typing import Optional


def record_change(previous: dict, current: dict, message_id: Optional[str]) -> dict:
    before = previous.get("structure") or []
    after = current.get("structure") or []
    if not after or len(after) > 24:
        return current
    old = {n["id"]: n for n in before}
    changed = [n for n in after if old.get(n["id"]) != n]
    history = list(previous.get("map_edits") or [])
    if not changed or (message_id and history and history[-1].get("message") == message_id):
        return dict(current, map_edits=history)
    # The initial frame and periodic checkpoints are complete. Older attempts
    # with a final tree do not acquire fabricated earlier turns.
    if not history and before:
        history.append({"message": None, "nodes": [dict(n) for n in before], "base": True})
    frame = {"message": str(message_id) if message_id else None,
             "nodes": [dict(n) for n in changed]}
    history.append(frame)
    if len(history) > 40:
        merged = {n["id"]: n for item in history[:2] for n in item["nodes"]}
        history[:2] = [{"message": None, "nodes": list(merged.values()), "base": True}]
    return dict(current, map_edits=history)
