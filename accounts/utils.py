import logging
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)

SENTIMENT_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
TOXICITY_MODEL_NAME = "unitary/toxic-bert"
SENTIMENT_LABELS = ["negative", "neutral", "positive"]

NEGATION_WORDS = ["not", "no", "never", "n't", "isn't", "don't", "won't", "can't", "shouldn't"]
OBVIOUS_NEGATIVE = ["bad", "terrible", "awful", "horrible", "worst", "hate", "dislike"]
OBVIOUS_POSITIVE = ["good", "great", "awesome", "amazing", "fantastic", "love", "excellent"]
TOXIC_KEYWORDS = [
    "toxic",
    "stupid",
    "idiot",
    "shit",
    "hell",
    "trash",
    "loser",
    "dumb",
    "moron",
    "bitch",
]


@lru_cache(maxsize=1)
def _load_models():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    sentiment_tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL_NAME)
    sentiment_model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL_NAME)

    toxicity_tokenizer = AutoTokenizer.from_pretrained(TOXICITY_MODEL_NAME)
    toxicity_model = AutoModelForSequenceClassification.from_pretrained(TOXICITY_MODEL_NAME)

    return {
        "sentiment_tokenizer": sentiment_tokenizer,
        "sentiment_model": sentiment_model,
        "toxicity_tokenizer": toxicity_tokenizer,
        "toxicity_model": toxicity_model,
    }


def _rule_based_classification(text):
    text_lower = text.lower().strip()
    has_negation = any(neg in text_lower for neg in NEGATION_WORDS)

    negative_words_found = [word for word in OBVIOUS_NEGATIVE if word in text_lower]
    positive_words_found = [word for word in OBVIOUS_POSITIVE if word in text_lower]
    toxic_words_found = [word for word in TOXIC_KEYWORDS if word in text_lower]

    if toxic_words_found:
        return "toxic"

    if has_negation:
        if negative_words_found and not positive_words_found:
            return "positive"
        if positive_words_found and not negative_words_found:
            return "negative"
    else:
        if negative_words_found and not positive_words_found:
            return "negative"
        if positive_words_found and not negative_words_found:
            return "positive"

    return "neutral"


def classify_comment(text):
    text_lower = text.lower().strip()
    fallback_sentiment = _rule_based_classification(text)

    # Obvious toxicity should not depend on model availability.
    if fallback_sentiment == "toxic":
        return "toxic"

    try:
        models = _load_models()
    except Exception as exc:
        logger.warning("Falling back to rule-based comment classification: %s", exc)
        return fallback_sentiment

    try:
        tox_inputs = models["toxicity_tokenizer"](text, return_tensors="pt", truncation=True)
        tox_outputs = models["toxicity_model"](**tox_inputs)
        tox_score = torch.sigmoid(tox_outputs.logits)[0][0].item()
        if tox_score > 0.5:
            return "toxic"

        sent_inputs = models["sentiment_tokenizer"](text, return_tensors="pt", truncation=True)
        sent_outputs = models["sentiment_model"](**sent_inputs)
        sent_label_id = torch.argmax(sent_outputs.logits, dim=1).item()
        return SENTIMENT_LABELS[sent_label_id]
    except Exception as exc:
        logger.warning("Model inference failed, using rule-based classification: %s", exc)
        return fallback_sentiment
