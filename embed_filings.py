"""Online corpus preparation and local pinned-model inference; excluded from the offline fit."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
from lxml import etree

from fetch_external import ANNUAL, HEADERS, REG, dated_header, submissions
from filing_text import business_passage, redact
from sec_cache import get

BASE = Path(__file__).resolve().parent
MODEL = "BAAI/bge-base-en-v1.5"
REVISION = "70e8c52057794ed37381f7da00a03097927500a7"
CACHE = BASE / "cache" / "bge"
TEXT = BASE / "research" / "passages.parquet"


def extract_record(row, company):
    row = dict(row)
    try:
        raw = get(row["document_url"])
        heading, passage = business_passage(raw, row["form"] in ANNUAL)
        masked, aliases = redact(
            passage, [company.company_name, row["filed_name"]], company.ticker
        )
        digest = hashlib.sha256(raw).hexdigest()
    except (OSError, RuntimeError, ValueError, etree.LxmlError) as error:
        print(row["stock_id"], row["accession"], str(error), flush=True)
        heading, masked, digest, aliases = "", "", "", []
    row.update(
        section_heading=heading,
        masked_passage=masked,
        document_sha256=digest,
        declared_aliases=aliases,
    )
    return row


def fetch_passages():
    source = pd.read_parquet(HEADERS)
    source = source.loc[source.stock_id.notna()]
    companies = pd.read_csv(BASE / "data/companies.csv", keep_default_na=False)
    lookup = {c.stock_id: c for c in companies.itertuples()}
    records = {}

    def extract(row, company):
        key = (row["stock_id"], row["accession"])
        if key not in records:
            records[key] = extract_record(row, company)
        return records[key]["masked_passage"]

    for i, row in enumerate(source.to_dict("records")):
        company = lookup[row["stock_id"]]
        if not extract(row, company):
            # Some final registration amendments add only an exhibit.
            # Go backwards from the verified date of that exact source.
            forms = ANNUAL if company.status == "established" else REG
            day = row["available_date"]
            try:
                history = submissions(company.sec_cik, day, forms)
                options = history[
                    history.form.isin(forms)
                    & (history.filingDate <= day)
                    & (history.accessionNumber != row["accession"])
                ]
                options = options.sort_values(
                    ["filingDate", "acceptanceDateTime"], ascending=False
                )
                for prior in options.head(3).itertuples():
                    try:
                        previous = dated_header(company, prior, day)
                        if extract(previous, company):
                            break
                    except (
                        OSError,
                        RuntimeError,
                        ValueError,
                        etree.LxmlError,
                    ) as error:
                        print(
                            company.stock_id,
                            prior.accessionNumber,
                            str(error),
                            flush=True,
                        )
            except (OSError, RuntimeError, ValueError, etree.LxmlError) as error:
                print(company.stock_id, str(error), flush=True)
        if (i + 1) % 30 == 0:
            print("Checked", i + 1, "of", len(source), flush=True)
    passages = pd.DataFrame(records.values())
    TEXT.parent.mkdir(exist_ok=True)
    passages.to_parquet(TEXT, index=False)
    print(
        "Usable passages:",
        passages.masked_passage.ne("").sum(),
        "/",
        len(passages),
        flush=True,
    )


def download_model():
    import shutil

    from huggingface_hub import HfApi, snapshot_download

    if shutil.disk_usage(BASE).free < 2_000_000_000:
        raise RuntimeError("Less than 2 GB of free space")
    info = HfApi().model_info(MODEL, revision=REVISION)
    if info.sha != REVISION:
        raise ValueError("unexpected model revision")
    path = snapshot_download(
        MODEL,
        revision=REVISION,
        cache_dir=CACHE,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "vocab.txt",
        ],
    )
    print("Verified snapshot", Path(path).name, flush=True)


def embed():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    snapshot = CACHE / "models--BAAI--bge-base-en-v1.5" / "snapshots" / REVISION
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    encoder = AutoModel.from_pretrained(
        snapshot, local_files_only=True, attn_implementation="eager"
    ).eval()
    source = pd.read_parquet(TEXT)
    embeddings = [None] * len(source)
    batch, owners = [], []
    pooled = {}

    def flush():
        if not batch:
            return
        inputs = tokenizer.pad(batch, padding=True, return_tensors="pt")
        with torch.inference_mode():
            vectors = encoder(**inputs).last_hidden_state[:, 0]
            vectors = torch.nn.functional.normalize(vectors, dim=1).cpu().numpy()
        for i, v in zip(owners, vectors):
            pooled.setdefault(i, []).append(v.copy())
        owners.clear()
        batch.clear()

    for i, text in enumerate(source.masked_passage):
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False, verbose=False)
        width = 224
        count = min(3, int(np.ceil(len(ids) / width)))
        for start in np.linspace(0, max(0, len(ids) - width), count, dtype=int):
            batch.append(
                {
                    "input_ids": tokenizer.build_inputs_with_special_tokens(
                        ids[start : start + width]
                    )
                }
            )
            owners.append(i)
            if len(batch) == 12:
                flush()
        if i % 30 == 0:
            print("Encoded", i, "of", len(source), flush=True)
    flush()
    for i, vectors in pooled.items():
        mean = np.mean(vectors, axis=0)
        embeddings[i] = (mean / np.linalg.norm(mean)).astype(np.float32)
    source["embedding"] = embeddings
    source["model"] = np.where(source.masked_passage.ne(""), MODEL, "")
    source["revision"] = np.where(source.masked_passage.ne(""), REVISION, "")
    source.to_parquet(BASE / "research" / "encoded.parquet", index=False)
    print("Embedded", len(pooled), "dated passages", flush=True)


def pack():
    stocks = pd.read_parquet(BASE / "research" / "encoded.parquet").assign(
        record_type="issuer filing"
    )
    reports = pd.read_parquet(BASE / "research" / "portfolios.parquet")
    reports = reports.drop(columns=["position_values"], errors="ignore").assign(
        record_type="manager filing"
    )
    combined = pd.concat([stocks, reports], ignore_index=True, sort=False)
    temporary = BASE / "research" / "external.partial"
    combined.to_parquet(temporary, index=False, compression="zstd")
    if temporary.stat().st_size >= 100_000_000:
        raise ValueError("external.parquet exceeds the handout limit")
    temporary.replace(BASE / "external.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["text", "model", "embed", "pack"])
    stage = parser.parse_args().stage
    {"text": fetch_passages, "model": download_model, "embed": embed, "pack": pack}[
        stage
    ]()
