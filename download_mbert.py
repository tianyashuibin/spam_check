from transformers import AutoTokenizer, AutoModelForSequenceClassification


MODEL_NAME = "google-bert/bert-base-multilingual-cased"
OUTPUT_DIR = "./spam_model_base"


def main() -> None:
    """Download MBERT base model and tokenizer to a local directory."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
    )

    tokenizer.save_pretrained(OUTPUT_DIR)
    model.save_pretrained(OUTPUT_DIR)


if __name__ == "__main__":
    main()
