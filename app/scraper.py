import aiohttp
from bs4 import BeautifulSoup
from app.utils import log_time

class NewsScraper:
    @log_time
    async def fetch(self, url: str):
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                return await response.text()

    async def parse(self, html: str):
        soup = BeautifulSoup(html, "html.parser")
        return soup.get_text()