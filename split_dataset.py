from pathlib import Path
import random
import inflection
import shutil

DATASET_SOURCE_DIR = Path("source_dataset")
DATASET_DESTINATION_DIR = Path("destination_dataset")
DATASET_TRAIN_SIZE = 0.8
DATASET_TRAIN_DIR = DATASET_DESTINATION_DIR / "train"
DATASET_VAL_DIR = DATASET_DESTINATION_DIR / "val"
DATASET_TEST_DIR = DATASET_DESTINATION_DIR / "test"
DATASET_TEST_BUS_INDEX = "0"

SEED=0

if __name__ == "__main__":
    random.seed(SEED)

    for split_dir in [DATASET_TRAIN_DIR, DATASET_VAL_DIR, DATASET_TEST_DIR]:
        split_dir.mkdir(parents=True, exist_ok=True)

    train_count = 0
    val_count = 0
    test_count = 0

    for class_dir in DATASET_SOURCE_DIR.iterdir():
        if not class_dir.is_dir():
            continue

        class_name = inflection.underscore(class_dir.name)

        for split_dir in [DATASET_TRAIN_DIR, DATASET_VAL_DIR, DATASET_TEST_DIR]:
            (split_dir / class_name).mkdir(parents=True, exist_ok=True)

        trainval_images = []

        for img_path in class_dir.glob("*.jpg"):
            bus_index = img_path.stem.split("_")[-1]

            if bus_index == DATASET_TEST_BUS_INDEX:
                test_count += 1
                shutil.copy2(img_path, DATASET_TEST_DIR / class_name / img_path.name)
            else:
                trainval_images.append(img_path)

        random.shuffle(trainval_images)

        split_idx = int(len(trainval_images) * DATASET_TRAIN_SIZE)
        train_imgs = trainval_images[:split_idx]
        val_imgs = trainval_images[split_idx:]

        for img_path in train_imgs:
            train_count += 1
            shutil.copy2(img_path, DATASET_TRAIN_DIR / class_name / img_path.name)

        for img_path in val_imgs:
            val_count += 1
            shutil.copy2(img_path, DATASET_VAL_DIR / class_name / img_path.name)

    print(f"Train: {train_count}")
    print(f"Val: {val_count}")
    print(f"Test: {test_count}")
