# Data

`sample_corpus.json` is one generated world, committed so the format can be inspected
without running anything: 400 passages, 339 gold facts, 78 questions.

Everything the benchmark uses is generated from a seed, so the corpora are reproducible
rather than stored:

```bash
graphdecide generate --out data/my_corpus.json --corpus-size 2000 --dispersion 0.5
```

## Format

```jsonc
{
  "name": "sample",
  "meta":     { "seed": 0, "dispersion": 0.9, "n_facts": 339, ... },
  "entities": { "Priya Raman": "person", "Project Kestrel": "project", ... },
  "chunks":   [ { "id": "c00001", "title": "...", "text": "...",
                  "fact_keys": [["Priya Raman", "member_of", "Granite"]] } ],
  "triples":  [ { "head": "...", "rel": "...", "tail": "...", "chunk_id": "c00001" } ],
  "questions":[ { "id": "q00001", "qtype": "two_hop", "text": "...",
                  "answers": ["Lisbon"], "answer_kind": "span",
                  "gold_chunks": ["c00041", "c00068"],
                  "gold_triples": [ ... ], "hops": 2 } ]
}
```

The guarantee that makes the benchmark work: every fact is stated in exactly one
chunk, and `gold_chunks` lists precisely the chunks a reader must see. A test asserts
this for every question (`tests/test_corpus.py`).

## Using your own data

No generated corpus is needed to get an answer for your own deployment. The web app's
**Your data** tab, and `POST /api/upload`, take passages and question/answer pairs and
score all four systems on them. Read `src/graphdecide/api/byod.py` first: with no
ontology the graph is built from entity co-occurrence, and scoring falls back to
whether the known answer appears in the retrieved context, both of which are weaker
than the generated benchmark's guarantees.
