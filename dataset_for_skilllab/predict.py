
import torch
import torch.nn as nn

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification
)

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

BASE_MODEL = "distilbert-base-multilingual-cased"

E1_PATH = BASE_DIR / "exp1" / "results" / "exp1_distilbert"
E2_PATH = BASE_DIR / "exp2" / "results" / "exp2_distilbert"
E3_PATH = BASE_DIR / "exp3" / "results" / "exp3_dual_distilbert" / "best_model.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\nDevice:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# E3 MODEL ARCHITECTURE
# Must match train.py exactly
# ==========================================

class DualDistilBERT(nn.Module):

    def __init__(self, model_name):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(model_name)

        hidden_size = self.encoder.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(hidden_size * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 2)
        )

    def forward(
        self,
        title_input_ids,
        title_attention_mask,
        comment_input_ids,
        comment_attention_mask
    ):

        title_output = self.encoder(
            input_ids=title_input_ids,
            attention_mask=title_attention_mask
        )

        comment_output = self.encoder(
            input_ids=comment_input_ids,
            attention_mask=comment_attention_mask
        )

        title_embedding = title_output.last_hidden_state[:, 0, :]
        comment_embedding = comment_output.last_hidden_state[:, 0, :]

        combined = torch.cat(
            [title_embedding, comment_embedding],
            dim=1
        )

        return self.classifier(combined)


# ==========================================
# MODEL LOADING (LAZY LOADING)
# ==========================================

models = {}


def load_e1():

    if "e1" not in models:

        print("\nLoading E1...")

        tokenizer = AutoTokenizer.from_pretrained(E1_PATH)

        model = AutoModelForSequenceClassification.from_pretrained(
            E1_PATH
        ).to(DEVICE)

        model.eval()

        models["e1"] = (model, tokenizer)

    return models["e1"]


def load_e2():

    if "e2" not in models:

        print("\nLoading E2...")

        tokenizer = AutoTokenizer.from_pretrained(E2_PATH)

        model = AutoModelForSequenceClassification.from_pretrained(
            E2_PATH
        ).to(DEVICE)

        model.eval()

        models["e2"] = (model, tokenizer)

    return models["e2"]


def load_e3():

    if "e3" not in models:

        print("\nLoading E3...")

        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

        model = DualDistilBERT(BASE_MODEL)

        state_dict = torch.load(
            E3_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(state_dict)

        model.to(DEVICE)
        model.eval()

        models["e3"] = (model, tokenizer)

    return models["e3"]


# ==========================================
# PREDICTION RESULT
# ==========================================

def format_result(logits):

    probabilities = torch.softmax(logits.float(), dim=1)[0]

    spam_probability = probabilities[1].item()
    not_spam_probability = probabilities[0].item()

    prediction = (
        "SPAM" if spam_probability >= 0.5
        else "NOT SPAM"
    )

    return {
        "prediction": prediction,
        "spam_probability": spam_probability * 100,
        "not_spam_probability": not_spam_probability * 100
    }


def display_result(name, result):

    print(f"\n{name}")
    print("-" * 40)

    print("Prediction:", result["prediction"])

    print(
        f"Spam probability:     {result['spam_probability']:.2f}%"
    )

    print(
        f"Not spam probability: {result['not_spam_probability']:.2f}%"
    )


# ==========================================
# E1: COMMENT ONLY
# ==========================================

@torch.no_grad()
def predict_e1(comment):

    model, tokenizer = load_e1()

    inputs = tokenizer(
        comment,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128
    ).to(DEVICE)

    logits = model(**inputs).logits

    return format_result(logits)


# ==========================================
# E2: TITLE + COMMENT CONCATENATION
# ==========================================

@torch.no_grad()
def predict_e2(title, comment):

    model, tokenizer = load_e2()

    text = f"Video title: {title.strip()} [SEP] Comment: {comment.strip()}"

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128
    ).to(DEVICE)

    logits = model(**inputs).logits

    return format_result(logits)


# ==========================================
# E3: DUAL INPUT + FEATURE FUSION
# ==========================================

@torch.no_grad()
def predict_e3(title, comment):

    model, tokenizer = load_e3()

    title_inputs = tokenizer(
        title.strip(),
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=48
    ).to(DEVICE)

    comment_inputs = tokenizer(
        comment.strip(),
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=80
    ).to(DEVICE)

    logits = model(
        title_input_ids=title_inputs["input_ids"],
        title_attention_mask=title_inputs["attention_mask"],
        comment_input_ids=comment_inputs["input_ids"],
        comment_attention_mask=comment_inputs["attention_mask"]
    )

    return format_result(logits)


# ==========================================
# INTERACTIVE CLI
# ==========================================

def main():

    print("\n========================================")
    print("     YOUTUBE SPAM COMMENT CLASSIFIER")
    print("========================================")

    while True:

        print("\nChoose an experiment:")
        print("1. E1 - Comment Only")
        print("2. E2 - Title + Comment Concatenation")
        print("3. E3 - Dual Input + Feature Fusion")
        print("4. All Models")
        print("0. Exit")

        choice = input("\nYour choice: ").strip()

        if choice == "0":
            print("\nGoodbye!")
            break

        if choice not in {"1", "2", "3", "4"}:
            print("\nInvalid choice. Try again.")
            continue

        title = ""

        if choice in {"2", "3", "4"}:

            title = input("\nEnter video title: ").strip()

            if not title:
                print("Video title cannot be empty.")
                continue

        comment = input("\nEnter YouTube comment: ").strip()

        if not comment:
            print("Comment cannot be empty.")
            continue

        print("\nRunning prediction...")

        try:

            if choice == "1":

                result = predict_e1(comment)
                display_result("E1 - Comment Only", result)

            elif choice == "2":

                result = predict_e2(title, comment)
                display_result("E2 - Concatenation", result)

            elif choice == "3":

                result = predict_e3(title, comment)
                display_result("E3 - Dual Input", result)

            elif choice == "4":

                result1 = predict_e1(comment)
                result2 = predict_e2(title, comment)
                result3 = predict_e3(title, comment)

                print("\n========== COMPARISON ==========")

                display_result("E1 - Comment Only", result1)
                display_result("E2 - Concatenation", result2)
                display_result("E3 - Dual Input", result3)

        except Exception as e:

            print("\nPrediction failed!")
            print("Error:", e)

        print("\n" + "=" * 45)


if __name__ == "__main__":
    main()
