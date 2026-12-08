# Who Should Be in the Room

Place the four supplied course CSVs in `data/`. I verified the rebuild with Python 3.12 and the packages in `requirements.txt`. [Course files and handout](https://github.com/nikhilgeorge2/PlakshaAMLB-Monsoon2026/tree/03da750800523367e1c75657031b6cec05b43541/homework/hw4)

Run these commands in this directory.

```sh
python make_vectors.py
python check_tables.py stocks.csv managers.csv
python backtest.py
python compare.py
```

The first command rebuilds the submitted tables offline. The last two reproduce the historical scores, uncertainty estimates, factor comparisons and prospective checks. The latter checks freeze the shared fit and advance only an upcoming issuer's own public information.

## External data preparation

The pinned passage embeddings, dated SICs, filing provenance and historical manager share lists are in `external.parquet`. To regenerate the external inputs, install Requests, lxml, Hugging Face Hub, Transformers, PyTorch and safetensors. Run the following commands in order.

```sh
python fetch_external.py headers
python fetch_portfolios.py
python embed_filings.py text
python embed_filings.py model
python embed_filings.py embed
python embed_filings.py pack
```

SEC responses are cached under `cache/sec/`. Intermediate files go in `research/`. The encoder loads its exact local snapshot and runs on the CPU. Online availability can vary. The submitted rebuild uses the included parquet.
