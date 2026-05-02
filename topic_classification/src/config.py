from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

DEFAULT_DATA_PATH = DATA_DIR / "twcs.csv"
TRAIN_RESULT_PATH = RESULTS_DIR / "model_benchmark.csv"
LABEL_ANALYSIS_PATH = RESULTS_DIR / "label_distribution.csv"
MODEL_ARTIFACT_PATH = MODELS_DIR / "best_topic_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "best_topic_model_meta.json"

# Model training setup
RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_FEATURES = 30000
NGRAM_RANGE = (1, 2)
MIN_TEXT_LENGTH = 5
MAX_TRAIN_ROWS = 80000
TEXT_COLUMN = "text"
LABEL_COLUMN = "topic_label"

# Six target categories requested for the project.
TOPIC_LABELS = [
    "Needs & Suggestions",
    "Approval & Liking",
    "Dissatisfaction & Complaints",
    "Consultation",
    "Billing",
    "Irrelevant",
]

# Used only when there is no manual label column.
RULE_BASED_KEYWORDS = {
    "Dissatisfaction & Complaints": [
        "suck",
        "hate",
        "broken",
        "issue",
        "problem",
        "error",
        "terrible",
        "awful",
        "angry",
        "frustrated",
        "worst",
        "not working",
        "failed",
        "wtf",
        "useless",
        "terribly",
        "not happy",
        "disappointed",
    ],
    "Approval & Liking": [
        "love",
        "great",
        "good",
        "awesome",
        "excellent",
        "amazing",
        "thanks",
        "thank you",
        "appreciate",
        "helpful",
        "perfect",
        "best",
        "nice",
        "well done",
    ],
    "Consultation": [
        "how to",
        "what is",
        "can you",
        "help",
        "question",
        "where is",
        "why is",
        "does this",
        "any update",
        "is there",
        "when will",
    ],
    "Needs & Suggestions": [
        "suggest",
        "recommend",
        "should",
        "could",
        "maybe",
        "idea",
        "would be better",
        "feature request",
        "wish you",
        "need",
        "i want",
        "please add",
    ],
    "Billing": [
        "bill",
        "billing",
        "charge",
        "charged",
        "refund",
        "payment",
        "invoice",
        "fee",
        "paid",
        "double charge",
        "price",
        "cost",
        "expensive",
        "subscription",
        "balance",
        "amount",
        "money",
        "deducted",
        "debit",
        "credit",
        "wallet",
        "transaction",
    ],
}