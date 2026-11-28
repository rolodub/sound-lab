"""UCS proposals from names (decision 0016 step 2)."""
import sqlite3

import pytest

from soundlab import registry, ucs

from test_registry import seeded  # noqa: F401  (fixture)
from test_inventory import library  # noqa: F401


@pytest.fixture(scope="module")
def m():
    return ucs.Matcher()


def test_the_pinned_list_is_complete():
    e = ucs.load()
    assert len(e) == 753 and len({x["category"] for x in e}) == 82
    assert all(x["subcategory_fr"] for x in e)
    assert any(x["catid"] == "WOODHndl" for x in e)              # the 8.2.1 fix


@pytest.mark.parametrize("path, catid", [
    ("SOUND IDEAS/Series 6000 - The General/6001/Door Wood Creak Open", "DOORWood"),
    ("Animaux/Tigre/Rugit/tigre rugit 3", "ANMLWcat"),
    ("SONOTHEQUE POLYSON 24bit BWF/métro station/metro arrivee quai", "TRNSbwy"),
    ("SONS DU MONDE/VIET NAM/marché hanoi", "AMBMrkt"),
    ("HOLLYWOOD EDGE/Sounds of Speed/SOS02/Car Ferrari Pass By Fast", "VEHCar"),
    ("SONOTHEQUE POLYSON 24bit BWF/portes fenêtres/porte immeuble/porte immeuble 01", "DOORMisc"),
])
def test_names_in_french_and_english_find_their_category(m, path, catid):
    assert m.best(ucs.file_parts(path))[0] == catid


def test_no_clue_no_proposal(m):
    assert m.best(ucs.file_parts("SECU/20121102.AAD/T001"))[0] is None


def test_path_cues():
    assert ucs.path_cues("SonoFilms", "Bruitages/Jacquou BRUITAGES/BOB9 V2/medias")["kind"][0] == "foley"
    assert ucs.path_cues("SecuFilms", "MAX/RUSHES_SON/MAX_LE_M.CA1/20121102.AAD")["kind"][0] == "production_sound"
    assert ucs.path_cues("FilmsConfo", "FEMMES/FEMMES SSeuls/x")["kind"][0] == "production_sound"
    assert ucs.path_cues("SonoCD", "SOUND IDEAS/5000")["kind"][0] == "commercial_library"
    assert ucs.path_cues("SecuFilms", "SECU_AUDIO/SESSIONS/BOB3/Session File Backups")["session_folder"]


def test_folder_roles():
    assert ucs.folder_proposal([("DOORWood", .7), ("DOORWood", .6), ("DOORMetl", .2)])[:2] == ("thematic", "DOORWood")
    assert ucs.folder_proposal([("DOORWood", .7), ("FEETMisc", .6), ("WATRFlow", .7)])[0] == "mixed"
    assert ucs.folder_proposal([(None, 0), (None, 0)])[0] == "unknown"


def test_proposals_are_written_as_labels_once(seeded, tmp_path):  # noqa: F811
    reg = seeded[0]
    n = registry.propose_ucs(reg, report_csv=str(tmp_path / "r.csv"))
    assert n["folders"] >= 4 and n["no_audio"] >= 1
    db = sqlite3.connect(reg)
    rows = dict(db.execute("SELECT target, value FROM current_labels WHERE field = 'folder_role'"))
    assert rows["SonoFilms/Sessions"] == "sessions"
    assert db.execute("SELECT count(*) FROM labels WHERE status != 'proposed'").fetchone()[0] == 0
    assert registry.propose_ucs(reg) == {"skipped": "already proposed with these rule versions"}
    assert (tmp_path / "r.csv").read_text().startswith("share,folder")


def test_rushes_get_no_ucs_category():
    c = ucs.path_cues("SecuFilms", "MAX/RUSHES_SON/MAX_LE_M.CA1/20121102.AAD")
    assert c["rushes"] and not ucs.path_cues("FilmsConfo", "FEMMES/FEMMES SSeuls/x")["rushes"]


def test_folder_confidence_follows_the_files():
    assert ucs.folder_proposal([("COMMisc", .1), ("COMMisc", .1)])[2] < 0.15
    assert ucs.folder_proposal([("DOORWood", .8), ("DOORWood", .8)])[2] == 0.8


def test_a_new_rule_version_withdraws_what_it_no_longer_proposes(seeded, monkeypatch):  # noqa: F811
    reg = seeded[0]
    registry.label(reg, "folder", "SonoFilms/Portes/Metal", "folder_role", "thematic", "roland", 1.0, "accepted")
    registry.label(reg, "asset", "x" * 64, "ucs_catid", "AIRBlow", "rule:ucs-terms@1", 0.2)
    registry.propose_ucs(reg)
    db = sqlite3.connect(reg)
    cur = dict(((t, f), (v, s)) for t, f, v, s in db.execute("SELECT target, field, value, status FROM current_labels"))
    assert cur[("x" * 64, "ucs_catid")] == (None, "rejected")             # withdrawn, history kept
    assert cur[("SonoFilms/Portes/Metal", "folder_role")] == ("thematic", "accepted")   # Roland's stays


def test_pro_tools_fade_files_are_ignored():
    """Roland 2026-11-28: every "Fade Files" folder holds Pro Tools' computed fades."""
    assert ucs.path_cues("SecuFilms", "SEVERN/SEV_Montage/Fade Files")["ignored"]
    assert ucs.path_cues("SonoFilms", "X/Bob 2/Fade Files/sub")["ignored"]
    assert not ucs.path_cues("SonoFilms", "Ambiances/Fondu enchaîné")["ignored"]
