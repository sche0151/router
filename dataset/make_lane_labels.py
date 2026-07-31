from pathlib import Path
import random
import csv


DATASET_DIR = Path("dataset/dataset_raw")

LANE_DIR = DATASET_DIR / "lane_present"
NO_LANE_DIR = DATASET_DIR / "no_lane"

OUTPUT_DIR = Path("dataset/dataset_labels")
OUTPUT_DIR.mkdir(exist_ok=True)

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEED = 42
random.seed(SEED)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(folder: Path, label: int):
    samples = []

    for path in folder.rglob("*"):
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            samples.append({
                "filepath": str(path),
                "label": label,
            })

    return samples


def write_csv(samples, output_path: Path):
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "label"])
        writer.writeheader()
        writer.writerows(samples)


def main():
    lane_samples = collect_images(LANE_DIR, label=1)
    no_lane_samples = collect_images(NO_LANE_DIR, label=0)

    print(f"Lane images:    {len(lane_samples)}")
    print(f"No-lane images: {len(no_lane_samples)}")

    samples = lane_samples + no_lane_samples
    random.shuffle(samples)

    n_total = len(samples)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)

    train_samples = samples[:n_train]
    val_samples = samples[n_train:n_train + n_val]
    test_samples = samples[n_train + n_val:]

    write_csv(train_samples, OUTPUT_DIR / "train.csv")
    write_csv(val_samples, OUTPUT_DIR / "val.csv")
    write_csv(test_samples, OUTPUT_DIR / "test.csv")

    print(f"Train samples: {len(train_samples)}")
    print(f"Val samples:   {len(val_samples)}")
    print(f"Test samples:  {len(test_samples)}")

    print("Done.")


if __name__ == "__main__":
    main()