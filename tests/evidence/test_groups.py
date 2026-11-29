"""Independent lab groups: last author, shared authors, institution, collective names."""

import evidence_fakes  # noqa: F401 - puts the repo on sys.path

from evidence import groups as G

ZAGREB = "Department of Pharmacology, School of Medicine, University of Zagreb, Šalata 11, 10000 Zagreb, Croatia."


def A(last, initials, aff=""):
    return {"name": f"{initials} {last}", "last": last, "initials": initials, "affiliation": aff}


def P(pmid, *authors):
    return {"pmid": pmid, "doi": None, "title": f"paper {pmid}", "authors": list(authors)}


def sikiric(pmid, first, aff=ZAGREB):
    return P(pmid, A(first, "X", aff), A("Seiwerth", "S", aff), A("Sikirić", "P", aff))


def test_three_sikiric_papers_and_one_unrelated_make_two_groups():
    papers = [sikiric("1", "Horvat"), sikiric("2", "Kovac"), sikiric("3", "Babic"),
              P("4", A("Smith", "J", "Department of Surgery, Stanford University, CA 94305, USA"),
                A("Lee", "K", "Department of Surgery, Stanford University, CA 94305, USA"))]
    out = G.group(papers)
    assert len(out) == 2
    assert out[0]["pmids"] == ["1", "2", "3"]
    assert out[0]["label"] == "Sikirić P lab, University of Zagreb"
    assert out[0]["institution"] == "University of Zagreb"
    assert out[1]["pmids"] == ["4"]
    assert [g["id"] for g in out] == [1, 2]


def test_collective_name_does_not_merge_unrelated_papers():
    study = {"name": "BPC Study Group", "last": "BPC Study Group", "initials": "", "affiliation": ""}
    papers = [P("1", A("Smith", "J"), study), P("2", A("Tanaka", "H"), study)]
    out = G.group(papers)
    assert len(out) == 2
    assert all("Study Group" not in g["label"] for g in out)


def test_collective_name_with_initials_is_still_skipped():
    a = {"name": "Peptide Investigators", "last": "Peptide Investigators", "initials": "P", "affiliation": ""}
    assert G.person(a) is None
    assert len(G.group([P("1", A("Smith", "J"), a), P("2", A("Tanaka", "H"), a)])) == 2


def test_missing_affiliations_still_group_by_last_author():
    papers = [P("1", A("Horvat", "M"), A("Sikiric", "P")), P("2", A("Kovac", "T"), A("Sikirić", "P"))]
    out = G.group(papers)
    assert len(out) == 1 and out[0]["institution"] == ""


def test_two_shared_authors_join_papers_with_different_last_authors():
    papers = [P("1", A("Seiwerth", "S"), A("Kolenc", "D"), A("Sikiric", "P")),
              P("2", A("Seiwerth", "S"), A("Kolenc", "D"), A("Drmic", "D"))]
    assert len(G.group(papers)) == 1
    one_shared = [P("1", A("Seiwerth", "S"), A("Sikiric", "P")), P("2", A("Seiwerth", "S"), A("Drmic", "D"))]
    assert len(G.group(one_shared)) == 2


def test_same_institution_joins_papers():
    aff = "Dept of Physiology, Medical Faculty University of Zagreb, 10000 Zagreb, Croatia"
    papers = [P("1", A("Horvat", "M", aff)), P("2", A("Kovac", "T", ZAGREB))]
    assert len(G.group(papers)) == 1


def test_institution_normalisation():
    assert G.institution(ZAGREB)[0] == "university of zagreb"
    assert G.institution("Rudjer Boskovic Institute, Bijenicka 54, Zagreb")[0] == "rudjer boskovic institute"
    assert G.institution("Private practice, 12345 Springfield") == ("", "")
    assert G.institution("") == ("", "")


def test_accents_and_name_spelling_match():
    assert G.person(A("Sikirić", "P")) == G.person(A("Sikiric", "PC")) == "sikiric p"
    assert G.person(A("Đurić", "M")) == "duric m"


def test_papers_without_authors_or_pmid_are_their_own_groups():
    papers = [{"pmid": None, "doi": "10.1/ABC", "title": "preprint", "authors": []},
              {"pmid": "9", "doi": None, "title": "x", "authors": []}]
    out = G.group(papers)
    assert sorted(g["pmids"][0] for g in out) == ["9", "doi:10.1/abc"]
    assert all(g["label"] == "Unattributed" for g in out)


def test_empty_input():
    assert G.group([]) == []


def key(aff):
    return G.institution(aff)[0]


def test_university_of_science_and_technology_keeps_its_city():
    tianjin = key("College of Bioengineering, Tianjin University of Science & Technology, No. 29, 13 Main Street")
    assert tianjin == "tianjin university of science and technology"
    assert tianjin != key("Hong Kong University of Science and Technology, Clear Water Bay, Hong Kong")
    assert key("University of Science and Technology, Beijing, China") != key(
        "University of Science and Technology, Hanoi, Vietnam")


def test_medical_university_is_not_the_city_university():
    gdansk = key("Department of Inorganic Chemistry, Faculty of Pharmacy, Medical University of Gdansk, 80-416 Gdansk")
    assert gdansk == "medical university of gdansk"
    assert gdansk != key("Department of Biochemistry, Medical University of Warsaw, 1 Banacha Str., Warsaw")
    assert gdansk != key("Faculty of Chemistry, University of Gdansk, Gdansk, Poland")


def test_generic_hospital_names_keep_their_city():
    assert key("Department of Surgery, University Hospital, Basel, Switzerland") != key(
        "Department of Surgery, University Hospital, Zurich, Switzerland")
    assert key("University Hospital Basel, Basel") == "university hospital basel"
    assert key("Institute of Pharmacology, Polish Academy of Sciences, Krakow") != key(
        "Institute of Pharmacology, Heidelberg University, Heidelberg")
    assert key("University Hospital") == ""  # no city to tell it apart, so no institution edge


def test_spelling_variants_of_one_university_match():
    assert key("Zagreb University, Croatia") == key(ZAGREB) == "university of zagreb"
    assert key("Case Western Reserve University School of Medicine, Cleveland, OH, USA.") == key(
        "School of Medicine, Case Western Reserve University, Cleveland, OH, USA.") == "case western reserve university"
    assert key("Medicinski fakultet, Sveučilište u Zagrebu, Šalata 3, Zagreb") == "university of zagreb"


def test_different_cities_hospitals_do_not_merge_labs():
    papers = [P("1", A("Meier", "H", "University Hospital, Basel, Switzerland")),
              P("2", A("Keller", "R", "University Hospital, Zurich, Switzerland"))]
    assert len(G.group(papers)) == 2
