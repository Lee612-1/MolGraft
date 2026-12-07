"""Extract downloaded ModelScope MMLU data.tar and verify both ARC-Challenge & MMLU."""
import glob
import tarfile
from pathlib import Path
import pandas as pd
from datasets import Dataset, DatasetDict, load_from_disk

raw_dir = Path("data/general_nlp/raw_ms/mmlu")
tar_path = raw_dir / "data.tar"
ext_dir = raw_dir / "extracted"
ext_dir.mkdir(parents=True, exist_ok=True)
with tarfile.open(tar_path) as tf:
    tf.extractall(ext_dir)
csvs = sorted(glob.glob(str(ext_dir / "**/*_test.csv"), recursive=True))
rows = []
ans_map = {"A": 0, "B": 1, "C": 2, "D": 3}
for cf in csvs:
    subj = Path(cf).name.replace("_test.csv", "")
    d = pd.read_csv(cf, header=None)
    for _, r in d.iterrows():
        ans = str(r[5]).strip()
        if ans in ans_map:
            rows.append({
                "question": str(r[0]),
                "subject": subj,
                "choices": [str(r[1]), str(r[2]), str(r[3]), str(r[4])],
                "answer": ans_map[ans],
            })
DatasetDict({"test": Dataset.from_list(rows)}).save_to_disk("data/general_nlp/mmlu")
arc = load_from_disk("data/general_nlp/arc_challenge")["test"]
mmlu = load_from_disk("data/general_nlp/mmlu")["test"]
print(f"VERIFIED ARC={len(arc)} rows, MMLU={len(mmlu)} rows ({len(csvs)} subjects)", flush=True)
