from fastapi import FastAPI,HTTPException
from app.services import FakeNewsService
from app.dataset import DatasetBuilder
from pydantic import BaseModel
from app.scraper import NewsScraper


app = FastAPI()

class NewsRequest(BaseModel):
    text: str

class NewsResponse(BaseModel):
    prediction: int
    label: str

service = FakeNewsService()
dataset = DatasetBuilder()
scraper = NewsScraper()

# 🔥 Train on startup (MLOps style)
@app.on_event("startup")
async def startup_event():
    service.load_model()
    

    if not service.is_trained:
        print("⚠ Training model...")
        texts, labels = dataset.load_kaggle_dataset()
        service.train(texts, labels)
        print("✅ Model trained")
    else:
        print("✅ Model loaded")
        
@app.post("/predict", response_model=NewsResponse)
async def predict(request: NewsRequest):
    try:
        result = service.predict(request.text)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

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