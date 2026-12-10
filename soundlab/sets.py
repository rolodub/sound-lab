"""Big sets of the library (Roland, 2026-12-10: "il faut d'abord avoir une vision claire des grands
ensembles"): before any UCS category, each folder belongs to one broad set — foley, wild tracks,
production rushes, field recordings, commercial libraries, mixes, sessions, loose sounds…

The set of a folder is, in order:
1. Roland's decision (`big_set` label) on the folder or on the nearest folder above it: one decision
   covers a whole branch; a lower decision overrides it; a decision with no value withdraws it.
2. Otherwise a proposal computed on the fly from the labels the machine already wrote (folder role
   and kind of sound, from path cues): nothing is stored for proposals. Folders whose file names
   gave a UCS category but whose path says nothing of the origin are "named effects"; folders
   with no clue at all are "loose" (vrac).

Pure functions over {target: {field: label row}}, so the review screen and the tests share them.
"""
from collections import defaultdict

SETS = ("foley", "wild_tracks", "production_rushes", "field_recording", "studio_recording",
        "commercial_library", "mix_stem", "synthesised", "named_effects", "sessions", "ignored", "loose")
KIND_TO_SET = {"foley": "foley", "production_sound": "wild_tracks", "field_recording": "field_recording",
               "studio_recording": "studio_recording", "commercial_library": "commercial_library",
               "mix_stem": "mix_stem", "synthesised": "synthesised"}
ROLE_TO_SET = {"ignored": "ignored", "sessions": "sessions", "production_rushes": "production_rushes"}


def ancestors(target: str) -> list[str]:
    """'Share/a/b' -> ['Share/a/b', 'Share/a', 'Share']: the folder itself first."""
    parts = target.split("/")
    return ["/".join(parts[:i]) for i in range(len(parts), 0, -1)]


def proposal(lab: dict) -> str:
    """The machine's set for a folder, from its role then its kind of sound."""
    role = (lab.get("folder_role") or {}).get("value")
    if role in ROLE_TO_SET:
        return ROLE_TO_SET[role]
    kind = (lab.get("kind_of_sound") or {}).get("value")
    if kind in KIND_TO_SET:
        return KIND_TO_SET[kind]
    # File names say what the sounds are (a UCS category was found) but not where they come from.
    return "named_effects" if role in ("thematic", "mixed") else "loose"


def decisions(labels: dict) -> dict[str, str | None]:
    """Roland's big_set decisions per target (None: decision withdrawn)."""
    out = {}
    for target, lab in labels.items():
        d = lab.get("big_set")
        if d and d.get("source") == "roland" and d.get("status") == "accepted":
            out[target] = d.get("value")
    return out


def resolve(target: str, labels: dict, decided: dict) -> tuple[str, str | None]:
    """(set, the target of the decision that gave it, or None for a machine proposal)."""
    for a in ancestors(target):
        if decided.get(a):
            return decided[a], a
    return proposal(labels.get(target, {})), None


def assign(stats: dict, labels: dict) -> dict[str, dict]:
    """Every folder with audio: its set, whether Roland decided it, and its counts."""
    decided = decisions(labels)
    out = {}
    for target, st in stats.items():
        if not st.get("audio"):
            continue
        s, by = resolve(target, labels, decided)
        out[target] = {"set": s, "by": by, "audio": st["audio"] or 0, "minutes": st.get("minutes") or 0}
    return out


def overview(assigned: dict) -> list[dict]:
    """Per set: folders, audio files, hours, and the share Roland has confirmed (in audio files)."""
    agg = {s: {"set": s, "folders": 0, "audio": 0, "minutes": 0.0, "confirmed": 0} for s in SETS}
    for a in assigned.values():
        g = agg[a["set"]]
        g["folders"] += 1
        g["audio"] += a["audio"]
        g["minutes"] += a["minutes"]
        g["confirmed"] += a["audio"] if a["by"] else 0
    rows = [g for g in agg.values() if g["folders"]]
    for g in rows:
        g["hours"] = round(g.pop("minutes") / 60, 1)
    return sorted(rows, key=lambda g: -g["audio"])


def children(assigned: dict, set_: str, prefix: str) -> list[dict]:
    """The next level below `prefix` ('' = the shares) among the folders of a set: one row per child,
    with its counts in this set, how many of its audio files are in other sets, and whether the
    child itself holds files (a leaf) or only subfolders."""
    depth = len(prefix.split("/")) if prefix else 0
    rows: dict = defaultdict(lambda: {"audio": 0, "minutes": 0.0, "folders": 0, "confirmed": 0, "other": 0,
                                      "has_sub": False, "decision": None})
    for target, a in assigned.items():
        if prefix and not (target == prefix or target.startswith(prefix + "/")):
            continue
        parts = target.split("/")
        if len(parts) <= depth:
            continue                                  # the prefix folder itself: shown by the caller
        child = "/".join(parts[:depth + 1])
        r = rows[child]
        if len(parts) > depth + 1:
            r["has_sub"] = True
        if a["set"] != set_:
            r["other"] += a["audio"]
            continue
        r["audio"] += a["audio"]
        r["minutes"] += a["minutes"]
        r["folders"] += 1
        r["confirmed"] += a["audio"] if a["by"] else 0
    out = []
    for child, r in rows.items():
        if not r["audio"]:
            continue
        r["hours"] = round(r.pop("minutes") / 60, 1)
        out.append({"target": child, "name": child.rsplit("/", 1)[-1], **r})
    return sorted(out, key=lambda r: -r["audio"])


def folders_in(assigned: dict, set_: str, prefix: str) -> list[tuple[str, int]]:
    """(folder, audio files) of a set under a prefix: where to draw random sounds from."""
    return [(t, a["audio"]) for t, a in assigned.items()
            if a["set"] == set_ and (not prefix or t == prefix or t.startswith(prefix + "/"))]
