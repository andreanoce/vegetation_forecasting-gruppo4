from src.core.runtime import get_device, set_seed
from src.preprocessing.batch_validation import verify_batch

ALL_SPLITS = ("train", "train_val", "val_id", "ood_s", "ood_t")


def main():
    """Avvia la pipeline."""
    from src.scripts.pipeline import main as pipeline_main
    pipeline_main()


if __name__ == "__main__":
    main()
