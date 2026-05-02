from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.topic_classifier import classify_topic, model_info

app = FastAPI(
    title="Topic Classification API",
    version="3.0.0",
    description="Single endpoint for topic classification plus a minimal health check.",
    contact={
        "name": "NLP Integration Team",
        "email": "team@example.com",
    },
)


class ClassifyRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=3,
        examples=["I cannot log in and was charged twice this month."],
        description="Customer message to classify.",
    )


@app.get("/health", summary="Health check", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "version": app.version,
        "model_ready": model_info()["model_exists"],
    }


@app.post("/classify_topic", summary="Classify text", tags=["Prediction"])
def classify_topic_api(request: ClassifyRequest):
    if not model_info()["model_exists"]:
        raise HTTPException(
            status_code=503,
            detail="Model not trained yet. Run: python -m src.model_comparison",
        )
    result = classify_topic(request.text)
    return {
        "text": request.text,
        "predicted_topic": result["topic"],
        "confidence_score": result["confidence"],
        "version": app.version,
    }
