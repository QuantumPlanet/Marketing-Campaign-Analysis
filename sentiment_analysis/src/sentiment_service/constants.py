from pathlib import Path

DATASET_FILENAME = "Social Media Engagement Dataset.xlsx"
MODEL_VERSION = "1.0.0"
TEXT_FIELDS = ("text_content", "hashtags", "mentions", "keywords")
NUMERIC_FIELDS = (
    "likes_count",
    "shares_count",
    "comments_count",
    "impressions",
    "engagement_rate",
    "user_engagement_growth",
)
COMMUNITY_FIELDS = (
    "impressions",
    "shares_count",
    "likes_count",
    "mentions_count",
    "user_engagement_growth",
)
DISCUSSION_FIELDS = (
    "comments_count",
    "engagement_rate",
    "shares_count",
    "question_flag",
)
LOG_SCALED_FIELDS = (
    "impressions",
    "shares_count",
    "likes_count",
    "comments_count",
    "mentions_count",
)
PREDICTION_LABELS = ("Positive", "Negative", "Neutral")
TRAINING_LABELS = ("Negative", "Neutral", "Positive")
RECOMMENDATION_PATTERNS = (
    r"\brecommend\b",
    r"best purchase",
    r"worth it",
    r"buy again",
    r"must have",
    r"not worth",
    r"would not recommend",
    r"never again",
    r"try it",
)
QUESTION_PATTERNS = (
    r"\?",
    r"thoughts",
    r"opinion",
    r"feedback",
    r"anyone",
    r"what do you think",
)
STRONG_POSITIVE_PATTERNS = (
    ("absolutely love", 2.6),
    ("highly recommend", 2.6),
    ("will recommend", 2.4),
    ("recommend it", 2.1),
    ("recommend it to my friends", 2.8),
    ("best purchase ever", 2.8),
    ("buy again", 2.2),
    ("worth it", 1.8),
    ("really happy", 2.2),
    ("so happy", 2.0),
    ("love this", 2.0),
    ("amazing", 1.6),
    ("great", 1.1),
)
STRONG_NEGATIVE_PATTERNS = (
    ("not worth", 2.8),
    ("would not recommend", 3.0),
    ("never again", 2.8),
    ("terrible", 2.6),
    ("awful", 2.6),
    ("disappointed", 2.2),
    ("refund", 2.0),
    ("poor quality", 2.0),
    ("slow", 1.2),
    ("bad", 1.2),
)
NEUTRAL_PATTERNS = (
    ("need more time", 2.0),
    ("still testing", 2.0),
    ("no strong opinion", 2.2),
    ("so far it is okay", 1.8),
    ("first impression", 1.5),
    ("not sure yet", 1.8),
    ("undecided", 1.8),
)
POSITIVE_TERMS = (
    "love",
    "happy",
    "recommend",
    "great",
    "amazing",
    "excellent",
    "awesome",
    "satisfied",
    "reliable",
)
NEGATIVE_TERMS = (
    "terrible",
    "awful",
    "disappointed",
    "bad",
    "refund",
    "broken",
    "slow",
    "poor",
    "worse",
)
NEUTRAL_TERMS = (
    "okay",
    "fine",
    "testing",
    "considering",
    "maybe",
    "undecided",
)


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def dataset_path() -> Path:
    return project_root() / DATASET_FILENAME
