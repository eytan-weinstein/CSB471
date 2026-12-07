import fsspec
from huggingface_hub import HfApi, hf_hub_url
import pandas as pd
import pyarrow.parquet as pq
import subprocess

repo = "ConvergeBio/uniclust30"

# Get shard filenames
api = HfApi()
files = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")]

columns = ["cluster_id", "num_aligned", "member_ids"]

tables = []

for i, filename in enumerate(files):
    url = hf_hub_url(repo, filename, repo_type="dataset")
    with fsspec.open(url, "rb", block_size=8 * 1024 * 1024) as f:
        table = pq.ParquetFile(f).read(columns=columns)
    tables.append(table)
    if (i + 1) % 25 == 0:
        print(f"Processed {i + 1}/{len(files)} shards")

df = pd.concat([table.to_pandas() for table in tables], ignore_index=True)

# Keep singleton clusters
singletons = df[df["num_aligned"] == 2].copy()

# Extract UniProt accession
singletons["uniprot_id"] = singletons["member_ids"].str[0]

# Total singletons (n = 25,694,818)
singletons = singletons[["cluster_id", "uniprot_id"]]

# Load SIFTS UniProt-to-PDB mapping
url = "https://ftp.ebi.ac.uk/pub/databases/msd/sifts/flatfiles/tsv/pdb_chain_uniprot.tsv.gz"
local_path = "pdb_chain_uniprot.tsv.gz"
subprocess.run(["wget", "-q", "-O", local_path, url], check=True)
sifts = pd.read_csv(
    local_path,
    sep="\t",
    comment="#",
    usecols=["SP_PRIMARY", "PDB", "CHAIN"],
).dropna(subset=["SP_PRIMARY", "PDB"])
sifts = pd.read_csv(
    "/Users/Eytan/Desktop/pdb_chain_uniprot.tsv.gz",
    sep="\t",
    comment="#",
    usecols=["SP_PRIMARY", "PDB", "CHAIN"],
).dropna(subset=["SP_PRIMARY", "PDB"])

# Deduplicate 
pdb_map = sifts[["SP_PRIMARY", "PDB"]].drop_duplicates()

# Inner join keeps only singletons with experimental PDB structures (n = 588) and attaches their 
# PDB IDs
has_pdb = singletons.merge(
    pdb_map,
    left_on="uniprot_id",
    right_on="SP_PRIMARY",
    how="inner",
).drop(columns=["SP_PRIMARY"])
print(len(pd.unique(has_pdb['uniprot_id'])))
has_pdb.to_csv("/Users/Eytan/Desktop/singletons_with_pdb.csv", index=False)