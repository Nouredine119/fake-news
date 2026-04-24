from app.services import FakeNewsService
from app.dataset import DatasetBuilder
from app.scraper import NewsScraper
from app.preprocessing import TextPreprocessor

class AppContainer:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(AppContainer, cls).__new__(cls)
            cls._instance.service = FakeNewsService()
            cls._instance.dataset = DatasetBuilder()
            cls._instance.scraper = NewsScraper()
            cls._instance.preprocessor = TextPreprocessor()
        return cls._instance