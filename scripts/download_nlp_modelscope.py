"""Download ARC-Challenge and MMLU cleanly via ModelScope and save as HF DatasetDicts."""
from __future__ import annotations

import glob
import os
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict
from modelscope.hub.snapshot_download import dataset_snapshot_download


def main():
    out = Path("data/general_nlp")
    raw = out / "raw_ms"
    raw.mkdir(parents=True, exist_ok=True)

    # 1. ARC-Challenge
    arc_dst = out / "arc_challenge"
    if not arc_dst.exists():
        for repo in ["modelscope/ai2_arc", "AI-ModelScope/ai2_arc", "allenai/ai2_arc", "opencompass/ai2_arc"]:
            try:
                print(f"Trying ARC from {repo}...", flush=True)
                p = dataset_snapshot_download(repo, local_dir=str(raw / "arc"))
                print(f"Downloaded ARC to {p}", flush=True)
                # Inspect parquet/jsonl files
                pqs = sorted(glob.glob(f"{p}/**/ARC-Challenge/test*.parquet", recursive=True))
                if not pqs:
                    pqs = sorted(glob.glob(f"{p}/**/*Challenge*test*.parquet", recursive=True))
                if not pqs:
                    pqs = sorted(glob.glob(f"{p}/**/*test*.parquet", recursive=True))
                print("ARC parquets:", pqs, flush=True)
                if pqs:
                    df = pd.concat([pd.read_parquet(x) for x in pqs], ignore_index=True)
                    DatasetDict({"test": Dataset.from_pandas(df, preserve_index=False)}).save_to_disk(str(arc_dst))
                    print(f"Saved ARC-Challenge ({len(df)} rows) -> {arc_dst}", flush=True)
                    break
                jsons = sorted(glob.glob(f"{p}/**/*Challenge*Test*.jsonl", recursive=True))
                if jsons:
                    df = pd.read_json(jsons[0], lines=True)
                    DatasetDict({"test": Dataset.from_pandas(df, preserve_index=False)}).save_to_disk(str(arc_dst))
                    print(f"Saved ARC-Challenge jsonl ({len(df)} rows) -> {arc_dst}", flush=True)
                    break
            except Exception as e:
                print(f"ARC fail {repo}: {type(e).__name__}: {str(e)[:150]}", flush=True)

    # 2. MMLU
    mmlu_dst = out / "mmlu"
    if not mmlu_dst.exists():
        for repo in ["modelscope/mmlu", "cais/mmlu", "opencompass/mmlu", "AI-ModelScope/mmlu"]:
            try:
                print(f"Trying MMLU from {repo}...", flush=True)
                p = dataset_snapshot_download(repo, local_dir=str(raw / "mmlu"))
                print(f"Downloaded MMLU to {p}", flush=True)
                pqs = sorted(glob.glob(f"{p}/**/all/test*.parquet", recursive=True))
                if not pqs:
                    pqs = sorted(glob.glob(f"{p}/**/test*.parquet", recursive=True))
                print("MMLU parquets:", len(pqs), pqs[:5], flush=True)
                if pqs:
                    dfs = []
                    for pq in pqs:
                        d = pd.read_parquet(pq)
                        if "subject" not in d.columns:
                            d["subject"] = Path(pq).parent.name
                        dfs.append(d)
                    df = pd.concat(dfs, ignore_index=True)
                    DatasetDict({"test": Dataset.from_pandas(df, preserve_index=False)}).save_to_disk(str(mmlu_dst))
                    print(f"Saved MMLU ({len(df)} rows) -> {mmlu_dst}", flush=True)
                    break
                csvs = sorted(glob.glob(f"{p}/**/test/*_test.csv", recursive=True))
                print("MMLU csvs:", len(csvs), flush=True)
                if csvs:
                    rows = []
                    ans_map = {"A": 0, "B": 1, "C": 2, "D": 3}
                    for cf in csvs:
                        subj = Path(cf).name.replace("_test.csv", "")
                        d = pd.read_csv(cf, header=None)
                        for _, r in d.iterrows():
                            if str(r[5]).strip() in ans_map:
                                rows.append({
                                    "question": str(r[0]),
                                    "subject": subj,
                                    "choices": [str(r[1]), str(r[2]), str(r[3]), str(r[4])],
                                    "answer": ans_map[str(r[5]).strip()],
                                })
                    DatasetDict({"test": Dataset.from_list(rows)}).save_to_disk(str(mmlu_dst))
                    print(f"Saved MMLU csv ({len(rows)} rows) -> {mmlu_dst}", flush=True)
                    break
            except Exception as e:
                print(f"MMLU fail {repo}: {type(e).__name__}: {str(e)[:150]}", flush=True)

    print("NLP_DOWNLOAD_DONE", flush=True)


if __name__ == "__main__":
    main()
