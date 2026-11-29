import skills


def test_missing_skill_is_empty():
    assert skills.load("nope") == ""
    assert skills.load("../app") == ""


def test_vendored_skills_load_and_trim():
    for name in ("literature-review", "paper-lookup", "database-lookup", "scientific-critical-thinking"):
        assert skills.load(name).strip()
    assert len(skills.load("literature-review", max_chars=100)) == 100


def test_license_records_commit():
    text = (skills.HERE / "LICENSE-kdense.md").read_text()
    assert "MIT License" in text
    assert "c21d13b3cc2894680229ba9959a53281acb9200e" in text
