import os

from datasets import load_dataset


def main():
    os.makedirs("data", exist_ok=True)
    print("Loading Spider dataset (train split)...")
    dataset = load_dataset("spider")
    print("Saving first 10 rows to data/spider_preview.csv ...")
    df = dataset["train"].select(range(10)).to_pandas()
    out_path = os.path.join("data", "spider_preview.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved preview to {out_path}")


if __name__ == "__main__":
    main()
