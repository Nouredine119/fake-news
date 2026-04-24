from fastapi import FastAPI,HTTPException
from app.services import FakeNewsService
from app.dataset import DatasetBuilder
from app.preprocessing import TextPreprocessor
from pydantic import BaseModel
from app.scraper import NewsScraper
from fastapi.responses import HTMLResponse
import os
from fastapi.middleware.cors import CORSMiddleware
import time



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

service = FakeNewsService()
dataset = DatasetBuilder()
scraper = NewsScraper()
preprocessor = TextPreprocessor()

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
async def predict_url(request: dict):  # or use Pydantic model
    url = request.get("url")
    if not url:
        raise HTTPException(status_code=400, detail="URL required")
    
    html = await scraper.fetch(url)
    text = await scraper.parse(html)
    result = service.predict(text)
    return result