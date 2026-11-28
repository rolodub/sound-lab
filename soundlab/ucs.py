"""UCS (Universal Category System) proposals from names: rule `ucs-terms`, then folder roles and kinds.

The UCS list (v8.2.1, public domain, with the French translation) is pinned in `data/ucs-8.2.1.csv`
(see `data/SOURCES.md`). Each audio file is scored from its own text — file name, then its folder
path (nearer folders weigh more), then its BWF description — against the terms of every UCS
subcategory: subcategory name (EN/FR), category name (EN/FR) and synonyms (EN/FR), each term
weighted by its rarity across the list. A folder whose files agree gets the CatID as a folder
proposal; a mixed folder (a foley reel, a CD of "The General") keeps proposals per file.

Separately, path cues propose the folder's role and kind of sound (foley, production sound…).
Everything is a *proposal* (status `proposed`, source `rule:…@N`, confidence): Roland accepts or
corrects; nothing is written to the library.
"""
import csv
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict

DATA = os.path.join(os.path.dirname(__file__), "data", "ucs-8.2.1.csv")
UCS_VERSION = "8.2.1"
RULE = "rule:ucs-terms@3"
CUES = "rule:path-cues@3"

STOP = set("""
a an and the of on in at to for with by from or vs de du des la le les l d et en au aux un une sur sous par pour
avec dans son sons sound sounds audio file files media medias wav wave bwf aif aiff sd2 pmf mp3 sfx fx efx bob bobine
v def final backup backups session sessions cd disc disk dsk series serie track tracks take prise pt part vol volume
collection complet complete library libraries sonotheque sono misc divers various autre autres general new old copy
copie mono stereo ms lr st ch l r c ls rs lfe surround sec bis roland
""".split())


def fold(text: str) -> str:
    """Lowercase ASCII, CamelCase split, separators to spaces."""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text or "")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("eaux"):
        return tok[:-1]
    if len(tok) > 3 and tok[-1] in "sx" and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def tokens(text: str) -> list[str]:
    return [stem(t) for t in fold(text).split() if t not in STOP and not t.isdigit() and len(t) > 1]


def load(path: str = DATA) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Matcher:
    """Inverted index term -> (CatID, weight); multi-word terms matched as phrases."""

    def __init__(self, entries: list[dict] | None = None):
        self.entries = {e["catid"]: e for e in (entries or load())}
        self.by_category = defaultdict(list)
        for e in self.entries.values():
            self.by_category[e["category"]].append(e["catid"])
        raw: dict[tuple, dict[str, float]] = defaultdict(dict)   # term (tokens) -> catid -> base weight

        def add(term: str, catid: str, w: float):
            t = tuple(tokens(term))
            if t and raw[t].get(catid, 0) < w:
                raw[t][catid] = w

        # A subcategory named like another category ("CLOCHES / PORTE", "AIRCRAFT / DOOR") is a
        # weak clue on its own: the category says more.
        category_names = {tuple(tokens(e[k])) for e in self.entries.values() for k in ("category", "category_fr")}
        for e in self.entries.values():
            cid = e["catid"]
            for sub in (e["subcategory"], e["subcategory_fr"]):
                if fold(sub) not in ("misc", "divers", "general", "generique"):
                    add(sub, cid, 1.0 if tuple(tokens(sub)) in category_names else 3.0)
                    add(f"{e['category']} {sub}", cid, 4.0)
                    add(f"{sub} {e['category_fr']}", cid, 4.0)
            for cat in (e["category"], e["category_fr"]):
                add(cat, cid, 2.0)
            for syns in (e["synonyms"], e["synonyms_fr"]):
                for s in (syns or "").split(","):
                    add(s, cid, 1.0)
        n = len(self.entries)
        self.terms: dict[tuple, list[tuple[str, float]]] = {}
        for t, cats in raw.items():
            idf = math.log(1 + n / len(cats))            # a term shared by many subcategories says little
            self.terms[t] = [(c, w * idf) for c, w in cats.items()]
        self.longest = max(len(t) for t in self.terms)

    def score(self, parts: list[tuple[str, float]]) -> Counter:
        """parts: (text, weight). Each matched term counts once per part, longest phrase first."""
        total: Counter = Counter()
        for text, weight in parts:
            toks = tokens(text)
            i = 0
            seen = set()
            while i < len(toks):
                for k in range(min(self.longest, len(toks) - i), 0, -1):
                    t = tuple(toks[i:i + k])
                    if t in self.terms:
                        if t not in seen:
                            seen.add(t)
                            for cid, w in self.terms[t]:
                                total[cid] += w * weight
                        i += k
                        break
                else:
                    i += 1
        return total

    def best(self, parts: list[tuple[str, float]]) -> tuple[str | None, float, Counter]:
        """(CatID, confidence 0..1, scores). The category is chosen first (each matched term
        counts once per category), then the subcategory inside it; when nothing distinguishes
        the subcategories, the category's MISC. Confidence: evidence x how clearly each wins."""
        s = self.score(parts)
        if not s:
            return None, 0.0, s
        cats: Counter = Counter()
        for cat, ids in self.by_category.items():
            vals = [s[c] for c in ids if s[c]]
            if vals:
                # the best subcategory plus a share of the evidence common to the category
                cats[cat] = max(vals) + 0.5 * (sum(vals) / len(ids))
        (cat, v1), *rest = cats.most_common(2) + [(None, 0.0)]
        cat_margin = (v1 - rest[0][1]) / v1
        subs = sorted(((s[c], c) for c in self.by_category[cat]), reverse=True)
        top, second = subs[0], subs[1] if len(subs) > 1 else (0.0, None)
        misc = next((c for c in self.by_category[cat] if self.entries[c]["subcategory"] == "MISC"), None)
        if top[0] - second[0] < 0.05 * top[0] and misc:
            cid, sub_margin = misc, 0.3                     # the category is known, not the subcategory
        else:
            cid, sub_margin = top[1], (top[0] - second[0]) / top[0]
        strength = 1 - math.exp(-v1 / 8)                    # little evidence -> low confidence
        conf = strength * (0.35 + 0.4 * cat_margin + 0.25 * sub_margin)
        return cid, round(conf, 3), s


def file_parts(relpath: str, description: str | None = None) -> list[tuple[str, float]]:
    """The file name weighs most, then its folders from the nearest up, then the BWF description."""
    *folders, name = relpath.split("/")
    parts = [(os.path.splitext(name)[0], 1.0)]
    for depth, f in enumerate(reversed(folders)):
        parts.append((f, 0.7 * 0.6 ** depth))
    if description:
        parts.append((description, 0.8))
    return parts


# --- Folder role and kind of sound, from path cues --------------------------------------------
VENDORS = ("sound ideas", "hollywood edge", "polyson", "bbc", "sonic science", "digiffects", "sound dogs",
           "boom library", "blastwave", "pro sound effects", "zoetrope", "sounds of speed", "signature series")
KIND_CUES = [  # (kind, regex on the folded path, weight)
    ("foley", r"\b(bruitages?|foley|brts|bruiteur)\b|\bbr$|\bbr\b", 1.0),
    ("production_sound", r"\b(rushes?|directs?|direct du|tournage|sons? seuls?|sseuls|ss|wild tracks?)\b"
                         r"|\baad\b|\b\d{2}y\d{2}m\d{2}\b|\b\d{8}\b", 0.9),
    ("mix_stem", r"\b(stems?|mixage|mix|premix|pre mix|m e|version internationale|vi|print)\b", 0.7),
    ("field_recording", r"\b(enregistrements?|rec|sons du monde|prise de son)\b", 0.5),
    ("synthesised", r"\b(synth|synthese|supercollider)\b", 0.5),
]
# Production rushes (recorder folders like "20121102.AAD", "07Y03M28", RUSHES, DIRECTS): takes of
# dialogue, labelled later by scene and take, not by a UCS category. Wild tracks (sons seuls) keep one.
RUSH_CUES = r"\b(rushes?|rush son|directs?|direct du|sons? directs?)\b|\baad\b|\b\d{2}y\d{2}m\d{2}\b"
# Ignored (Roland, 2026-11-28): "Fade Files" folders hold the fades Pro Tools computed for a
# session, not sounds of the library.
IGNORE_CUES = r"\bfade files?\b"
SESSION_CUES = r"\b(sessions?|session file backups|aafs?|omf|backups?|fade files|region groups|plug in settings)\b"


def path_cues(share: str, folder: str) -> dict:
    """{'kind': (value, confidence) | None, 'library': bool, 'session_folder': bool} from the path."""
    p = fold(f"{share} {folder}")
    if re.search(IGNORE_CUES, p):
        return {"kind": None, "library": False, "session_folder": True, "rushes": False, "ignored": True}
    if any(v in p for v in VENDORS):
        return {"kind": ("commercial_library", 0.9), "library": True, "session_folder": False, "rushes": False,
                "ignored": False}
    best = None
    for kind, rx, w in KIND_CUES:
        if re.search(rx, p) and (best is None or w > best[1]):
            best = (kind, w)
    return {"kind": best, "library": False, "session_folder": bool(re.search(SESSION_CUES, p)),
            "rushes": bool(re.search(RUSH_CUES, p)), "ignored": False}


def folder_proposal(file_best: list[tuple[str | None, float]], min_share: float = 0.6) -> tuple[str, str | None, float]:
    """(role, CatID, confidence) for a folder from its files' best CatIDs: `thematic` when most
    files agree, `mixed` otherwise, `unknown` when names say nothing. Confidence: how sure the
    agreeing files are x how many agree x how many files had a clue at all."""
    named = [(c, conf) for c, conf in file_best if c]
    if not named:
        return "unknown", None, 0.0
    votes: Counter = Counter()
    for c, conf in named:
        votes[c] += max(conf, 0.05)
    cid, v = votes.most_common(1)[0]
    share = v / sum(votes.values())
    coverage = len(named) / len(file_best)
    agreeing = [conf for c, conf in named if c == cid]
    conf = sum(agreeing) / len(agreeing) * share * coverage
    return ("thematic" if share >= min_share else "mixed"), cid, round(conf, 3)
