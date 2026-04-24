from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from fastapi.responses import HTMLResponse
import os
from fastapi.middleware.cors import CORSMiddleware
import time
from app.singleton import AppContainer


container = AppContainer()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for development only
    
    allow_methods=["*"],
    allow_headers=["*"],
)

class NewsRequest(BaseModel):
    text: str

class NewsResponse(BaseModel):
    prediction: int
    label: str

service = container.service
dataset = container.dataset
scraper = container.scraper
preprocessor = container.preprocessor

# 🔥 Train on startup (MLOps style)
@app.on_event("startup")
async def startup_event():
    service.load_model()
    

    if not service.is_trained:
        print("⚠ Training model...")
        texts, labels = dataset.load_welfake_dataset()
        service.train(texts, labels)
        print("✅ Model trained")
    else:
        print("✅ Model loaded")

class TextInput(BaseModel):
    text: str

@app.get("/", response_class=HTMLResponse)
async def root():
    file_path = os.path.join(os.path.dirname(__file__), "index.html")
    
    if not os.path.exists(file_path):
        return "<h1>index.html not found ❌</h1>"
    
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()  
        
@app.post("/predict")
async def predict(body: TextInput):
    if not body.text.strip():
        raise HTTPException(400, "Text cannot be empty.")
    t0 = time.perf_counter()
    result = service.predict(body.text)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    features = preprocessor.extract_features_manual(body.text)
    return {
        "label": result["label"],
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "processing_time_ms": round(elapsed_ms, 2),
        "features": features,
    }

# ✅ Fixed URL endpoint as well
@app.post("/predict-url")
async def predict_url(request: dict):
    url = request.get("url")
    if not url:
        raise HTTPException(status_code=400, detail="URL required")

    t0 = time.perf_counter()

    html = await scraper.fetch(url)
    text = await scraper.parse(html)

    result = service.predict(text)

    elapsed_ms = (time.perf_counter() - t0) * 1000

    features = preprocessor.extract_features_manual(text)

    return {
        "label": result["label"],
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "processing_time_ms": round(elapsed_ms, 2),
        "features": features,
    }
