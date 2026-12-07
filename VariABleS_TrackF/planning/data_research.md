# Italian data source: FineWeb-2 `ita_Latn` (task 20)

Researched 6 Dec 2026 (Sarah + AI). Sources: the dataset card at the pinned revision, the Hugging Face Hub file listing, the
dataset-viewer API, and 700 sampled documents tokenized locally. Everything below was read or measured, except where marked **estimate**.

## Identity

| Item | Value |
|---|---|
| Dataset | [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2), config `ita_Latn` |
| Revision to pin | `af9c13333eb981300149d5ca60a8e9d659b276b9` (main on 6 Dec 2026; card version v2.1.1, 27 Oct 2025) |
| Licence | ODC-By 1.0, plus Common Crawl Terms of Use. Attribution required: cite the paper below in the report |
| Paper | Penedo et al., *FineWeb2: One Pipeline to Scale Them All*, [arXiv:2506.20920](https://arxiv.org/abs/2506.20920) |

## Size and layout (at the pinned revision)

| Split | Files | Parquet size | Documents | UTF-8 text (card) | Words (card) |
|---|---|---|---|---|---|
| train | 85 (`data/ita_Latn/train/00X_000NN.parquet`) | 357.0 GB | 238,984,437 | 739.24 GB | 139.1B |
| test | 1 (`data/ita_Latn/test/000_00000.parquet`) | 63.8 MB | 41,029 | — | — |

- Train files come in groups by prefix: `000`–`003` have 18 files each (~4.8 GB per file, ~87 GB per group); `004` has 13 smaller files (9.0 GB in total).
  The card does not say what the prefix means.
- Each file has a SHA256 in the Hub listing (e.g. `train/000_00000.parquet`: `e7b3a646…6736`). The download script must record these in its manifest.

## Fields

`text`, `id` (Common Crawl record id), `dump` (e.g. `CC-MAIN-2013-20`), `url`, `date`, `file_path` (source WARC), `language`,
`language_script`, `language_score` (GlotLID), `top_langs`, `minhash_cluster_size`.

## Processing already done by FineWeb-2 (from the card)

- Language ID with GlotLID; per-language score thresholds. Lowest score in our 700 samples: 0.82.
- **MinHash deduplication per language, globally**: one document kept per near-duplicate cluster; the cluster size is stored in
  `minhash_cluster_size`. The card recommends "rehydration" (upsampling by cluster size) for best performance.
- FineWeb quality and Gopher filters (adapted per language); emails and public IPs anonymised; FTFY encoding fixes.

## Order of rows (measured, matters for slicing)

- **Rows are not shuffled.** Consecutive rows come in blocks from a single crawl dump. All 100 rows at each of 7 sampled offsets
  shared one dump.
- Within one file the dump changes between blocks: 10 offsets inside `train/000_00000` covered dumps from 2013 to 2023.
  So **a whole file mixes years, but the first rows of a file do not**.
- The share of documents with `minhash_cluster_size > 1` varies by position: 65–97% at offsets 0–120M, but 15% at offset 200M
  and 5% at offset 238.9M. A slice from one place in the split is therefore not representative.

## Token estimates with our frozen tokenizer (**estimate**)

From 700 documents (7 blocks of 100, so clustered; T3 will measure properly), counting one `<|bos|>` per document:

| Quantity | Value |
|---|---|
| Tokens per byte | 0.364 |
| Tokens per word | 2.38 |
| Tokens per document | mean 1,372, median 705 |
| Whole `ita_Latn` train | ~269B tokens |
| One ~4.8 GB train file | ~3.6B tokens |
| Official test split | ~56M tokens (41,029 docs × 1,372) |

Our need is ~1B tokens (largest run ~500M + pilots + headroom; dev and test ≥ 262,145 tokens each), i.e. well under one file.

## Download options

- Libraries: `huggingface_hub` and `datasets==5.0.1` (which brings `pyarrow`) are already in the course `requirements.txt`, so no new dependency.
  The local `.venv` does not have `pyarrow` yet: `pip install -r miniple-challenge_original/requirements.txt`.
- `hf_hub_download(..., revision=<pinned sha>)` downloads whole files with hash checking. `HfFileSystem` + `pyarrow` can read single row
  groups from a file without downloading all of it (row-group size not checked yet; needs `pyarrow`).
- `datasets.load_dataset(..., streaming=True)` reads in file order, so its first N rows are biased (see above). Don't use "first N rows".

## Slice vs split (documents always stay whole)

- **Slice** = which documents we download. One parquet row is one whole document, so sampling row groups never cuts a document.
- **Split** = assigning each whole document to train, dev or test, after deduplication and before tokenizing. A document is never in two splits.
- The course did the same for English (`miniple-challenge_original/prepare_data.py`, `pack_stream_across_targets`): one seeded,
  shuffled stream fills validation, then training files, and the tail of the document that fills a file is dropped rather than
  carried into the next file, "so slices cannot contain different fragments of the same source document".
- Cutting train into 2048-token windows during training splits documents, but every piece stays in train, so this is not leakage.
- We don't copy the course's 20,000-document streaming shuffle: with FineWeb-2's blocks of rows from one crawl dump, such a buffer
  would still be dominated by a few dumps.

## Recommendations for task 21 (to decide with the group)

1. **Sample row groups at random (fixed seed) across all 85 train files**, not the start of one file, so the slice covers all years
   and duplicate-cluster sizes. Record every file, row group and SHA256 in the manifest.
2. **Target ~1.2B tokens before deduplication**, then split by whole document into train / dev / test.
   Dev and test of ~5–10M tokens each are cheap and far above the 262,145 minimum.
3. **No rehydration**: keep each document once, so token counts and leakage checks stay simple. Report the `minhash_cluster_size`
   distribution of the slice and mention the card's warning as a limitation.
4. **Still run our own exact deduplication** (required by our rules). Expect it to remove almost nothing, since FineWeb-2 already
   deduplicated; record the count either way.
5. **No extra quality filter** for the first version: FineWeb-2's filters are already tuned per language. Any extra filter would be a second variable.
6. The official FineWeb-2 test split is an alternative source for dev/test, but the card does not say whether it was deduplicated
   against train. Use it only after an exact-hash overlap check; otherwise keep our own split (simpler).

## Task 21: decided slice (7 Dec, Sarah for the group)

Extra facts measured on 7 Dec (parquet footers of 6 files across all prefixes; 700 sampled rows):

- Every row group holds **1,000 documents** (~1–2 MB compressed, ~3 MB of text). The train split has ~239,000 row groups.
- A row group is not one website: each block of 100 sampled rows had 92–98 different sites.
- `continue_pretraining.py` evaluates dev on 128 × 2048 = 262,144 tokens, the same protocol as the English validation.
  The course built its English validation with 5M tokens (`prepare_data.py --val-tokens`) and evaluates the first 262k.

| # | Choice | Proposal | Why |
|---|---|---|---|
| 1 | Source | FineWeb-2 `ita_Latn` train, revision `af9c133` | decided 6 Dec |
| 2 | Sampling unit | **700 row groups** (700,000 documents) = the first 700 entries of `numpy.random.default_rng(1337).permutation(N)` over all N row groups of all 85 train files (listed in file-name order) | covers every crawl year and cluster size; ~960M tokens (**estimate**), ~1 GB download |
| 3 | Columns kept | `text`, `id`, `url`, `dump`, `minhash_cluster_size`, `language_score` | text plus provenance and slice statistics |
| 4 | Filters | none beyond FineWeb-2's; drop empty texts only | an extra filter would be a second variable |
| 5 | Rehydration | none: each document once | simple token accounting and leakage checks |
| 6 | Deduplication | exact: SHA256 of text after Unicode NFC and whitespace collapsing, before the split; keep the first copy | required by our rules; expected to remove very little |
| 7 | Split | shuffle documents (seed 1337), then fill **test ≥ 5M tokens**, then **dev ≥ 5M tokens**, the rest is **train** (expected ~950M; must be ≥ 800M) | mirrors the course's 5M validation; dev/test drawn from the same distribution as train |
| 8 | Train order | the same shuffled document order | no blocks of one crawl year in a row |
| 9 | Token budget headroom | train ≥ 800M = 1.6 × the largest planned run (500M); pilots, M1 and M2 each read train from the start, never reusing data within a run | M1 and M2 then see the same Italian documents in the same order |
| 10 | FineWeb-2's own test file | not used | the card does not say if it is deduplicated against train |
| 11 | Reported, not filtered | crawl-dump distribution, `minhash_cluster_size` distribution, share of test documents whose website also appears in train | lets the report discuss representativeness and site overlap honestly |

Effect if the estimate is off: the download script stops with an error if train ends up below 800M tokens. We would then take the next
row groups of the same permutation, which extends the slice without changing the documents already chosen.
