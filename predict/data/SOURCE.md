# Where the hemolysis data came from

Dataset: HemoPI-2 (main + validation), from the HemoPI web server (Raghava lab, IIIT-Delhi).
Positives are known peptides with high hemolytic efficiency; negatives are known non-hemolytic
peptides, both taken from the Hemolytik database. Counts as published: 552 positive, 462 negative
(1,014 unique sequences after merging; no sequence carried both labels).

Reference: Chaudhary et al. (2016) "A Web Server and Mobile App for Computing Hemolytic Potency of
Peptides." Sci Rep 6:22843. https://www.nature.com/articles/srep22843

Downloaded: 2026-11-29, from
https://webs.iiitd.edu.in/raghava/hemopi/data/HemoPI_2_dataset/{main,validation}/{pos,neg}.fa
(links listed on https://webs.iiitd.edu.in/raghava/hemopi/datasets.php)

License: the download page states none. The data is a public academic download, used here for
research benchmarking only. Check with the authors before redistributing outside this repo.

Files
- `hemopi2set/`  the four raw FASTA files, untouched. Treated as untrusted text and only parsed.
- `hemopi2.csv`  columns `sequence`, `hemolytic` (1 = hemolytic), built by `make_csv.py`.

Caveat: these are yes/no labels, so the task is `binary`. There are no HC50 numbers here, so the
regression path is tested only on made-up data.
