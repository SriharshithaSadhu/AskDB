import os

from datasets import load_dataset


def main():
    os.makedirs("data", exist_ok=True)
    # Prefer explicit token if provided; otherwise use anonymous access
    token = os.environ.get("ASKDB_HF_TOKEN") or os.environ.get("HF_TOKEN")
    # Use a clean local HF cache to avoid reading any global credentials
    project_hf_home = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".hf_home"))
    os.makedirs(project_hf_home, exist_ok=True)
    os.environ["HF_HOME"] = project_hf_home
    os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(project_hf_home, "hub")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    if token:
        print("Loading Spider dataset (train split) with provided token...")
        dataset = load_dataset("spider", token=token)
    else:
        print("Loading Spider dataset (train split) anonymously...")
        dataset = load_dataset("spider", trust_remote_code=False)
    print("Saving first 10 rows to data/spider_preview.csv ...")
    df = dataset["train"].select(range(10)).to_pandas()
    out_path = os.path.join("data", "spider_preview.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved preview to {out_path}")


if __name__ == "__main__":
    main()
