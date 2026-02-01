import argparse
from typing import List

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


BASE_MODEL_DIR = "./spam_model_base"
FINETUNED_MODEL_DIR = "./spam_model_final"
LABEL_MAP = {0: "normal", 1: "spam"}


def load_model_and_tokenizer(model_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict(texts: List[str], model_dir: str):
    tokenizer, model, device = load_model_and_tokenizer(model_dir)

    encodings = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt",
    )
    encodings = {k: v.to(device) for k, v in encodings.items()}

    with torch.no_grad():
        outputs = model(**encodings)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)
        scores, preds = torch.max(probs, dim=-1)

    results = []
    for text, label_id, score in zip(texts, preds.tolist(), scores.tolist()):
        label = LABEL_MAP.get(label_id, str(label_id))
        results.append((text, label, score))
    return results


def compare_predictions(texts: List[str]):
    base_results = predict(texts, BASE_MODEL_DIR)
    finetuned_results = predict(texts, FINETUNED_MODEL_DIR)

    combined = []
    for (text_b, label_b, score_b), (_, label_f, score_f) in zip(
        base_results, finetuned_results
    ):
        combined.append(
            (
                text_b,
                label_b,
                score_b,
                label_f,
                score_f,
            )
        )
    return combined


def main():
    parser = argparse.ArgumentParser(description="Test MBERT spam classifier")
    parser.add_argument(
        "texts",
        nargs="+",
        help="One or more texts to classify",
    )
    args = parser.parse_args()

    results = compare_predictions(args.texts)

    for text, base_label, base_score, finetuned_label, finetuned_score in results:
        print("====")
        print(f"Text: {text}")
        print(f"Base model prediction: {base_label} (score={base_score:.4f})")
        print(
            "Finetuned model prediction: "
            f"{finetuned_label} (score={finetuned_score:.4f})"
        )


if __name__ == "__main__":
    main()
