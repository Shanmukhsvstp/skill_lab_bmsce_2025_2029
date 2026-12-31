import os
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import uvicorn

# ---------- Config ----------
# Resolve relative to this file so the API works from any working directory
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spam_model")

# ---------- App ----------
app = FastAPI(title="Spam Comment Classifier", version="1.0.0")

# Load model on startup
print("Loading model...")
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()
print("Model loaded!")

# Allow CORS so Next.js frontend can call this API
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CommentRequest(BaseModel):
    comment: str


class PredictionResponse(BaseModel):
    comment: str
    is_spam: bool
    confidence: float
    spam_probability: float
    ham_probability: float


@app.get("/")
def root():
    return {"message": "Spam Classifier API is running. POST /predict with {\"comment\": \"...\"}"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: CommentRequest):
    text = request.comment

    inputs = tokenizer(text, truncation=True, padding="max_length", max_length=128, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    spam_prob = probs[0][1].item()
    ham_prob = probs[0][0].item()
    prediction = int(torch.argmax(outputs.logits, dim=-1).item())

    return PredictionResponse(
        comment=text,
        is_spam=bool(prediction),
        confidence=round(spam_prob if prediction == 1 else ham_prob, 4),
        spam_probability=round(spam_prob, 4),
        ham_probability=round(ham_prob, 4),
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)