
from pathlib import Path
import shutil

# Project paths
PROJECT = Path(__file__).resolve().parent

SOURCE = PROJECT / "dataset" / "original"
DEST = PROJECT / "dataset" / "four_classes"

# Original ID -> New ID
CLASS_MAP = {
    1: 0,  # Glass
    2: 1,  # Metal
    3: 2,  # Paper
    4: 3   # Plastic
}

CLASS_NAMES = ["glass", "metal", "paper", "plastic"]

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

def prepare():

    if not SOURCE.exists():
        raise FileNotFoundError(f"Dataset not found: {SOURCE}")

    print("Source:", SOURCE)
    print("Destination:", DEST)

    # Protect existing output
    if DEST.exists():
        answer = input(
            "Output already exists. Rebuild it? (yes/no): "
        ).strip().lower()

        if answer != "yes":
            print("Cancelled. Nothing changed.")
            return

        shutil.rmtree(DEST)

    total_images = 0
    total_objects = 0

    for split in ["train", "valid", "test"]:

        src_images = SOURCE / split / "images"
        src_labels = SOURCE / split / "labels"

        dst_images = DEST / split / "images"
        dst_labels = DEST / split / "labels"

        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)

        class_counts = [0, 0, 0, 0]
        kept_images = 0
        skipped_images = 0

        for image_path in src_images.iterdir():

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            label_path = src_labels / (
                image_path.stem + ".txt"
            )

            if not label_path.exists():
                skipped_images += 1
                continue

            new_lines = []

            for line in label_path.read_text().splitlines():

                parts = line.split()

                if len(parts) != 5:
                    raise ValueError(
                        f"Invalid label: {label_path}\n{line}"
                    )

                old_id = int(float(parts[0]))

                # Keep only the four target classes
                if old_id not in CLASS_MAP:
                    continue

                new_id = CLASS_MAP[old_id]

                # Replace class ID, preserve coordinates
                parts[0] = str(new_id)

                new_lines.append(" ".join(parts))
                class_counts[new_id] += 1

            # Skip images with no target objects
            if not new_lines:
                skipped_images += 1
                continue

            shutil.copy2(
                image_path,
                dst_images / image_path.name
            )

            (dst_labels / label_path.name).write_text(
                "\n".join(new_lines) + "\n"
            )

            kept_images += 1

        print(f"\n===== {split.upper()} =====")
        print("Kept images:", kept_images)
        print("Skipped images:", skipped_images)

        for i, name in enumerate(CLASS_NAMES):
            print(f"{name}: {class_counts[i]} objects")

        total_images += kept_images
        total_objects += sum(class_counts)

    # Create new data.yaml
    yaml_content = f"""path: '{DEST.resolve().as_posix()}'
train: train/images
val: valid/images
test: test/images

nc: 4
names: ['glass', 'metal', 'paper', 'plastic']
"""

    (DEST / "data.yaml").write_text(yaml_content)

    print("\n==============================")
    print("DATASET PREPARATION COMPLETE")
    print("==============================")
    print("Total images:", total_images)
    print("Total objects:", total_objects)
    print("Classes:", CLASS_NAMES)
    print("Config:", DEST / "data.yaml")


if __name__ == "__main__":
    prepare()
