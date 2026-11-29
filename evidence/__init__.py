"""
The peptide evidence graph: a compound name in, every paper about it out, with
what each paper studied, which lab did it, and how far the whole body of work
can be trusted.

    llm.py      one client for both model families (Claude and the local model)
    sources.py  PubMed and Europe PMC search, cached on disk
    extract.py  pull study fields out of each abstract, twice, and compare
    groups.py   which papers come from the same lab
    graph.py    put it together and tier the compound with router.decide
"""
