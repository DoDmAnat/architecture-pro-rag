import requests
from bs4 import BeautifulSoup
import os

URLS_FILE = "../urls.txt"
OUTPUT_DIR = "../origin_knowledge_base"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def clean_text(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["table", "style", "script", "sup"]):
        tag.decompose()
    paragraphs = [p.get_text(strip=True) for p in soup.find_all("p")]
    text = "\n".join(p for p in paragraphs if len(p) > 40)
    return text

with open(URLS_FILE, encoding="utf-8") as f:
    urls = [u.strip() for u in f if u.strip()]

for url in urls:
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        text = clean_text(resp.text)
        if not text:
            continue
        soup = BeautifulSoup(resp.text, "html.parser")
        title = soup.find("h1").get_text(strip=True)
        filename = title.replace(" ", "_").replace("/", "_") + ".txt"
        with open(os.path.join(OUTPUT_DIR, filename), "w", encoding="utf-8") as f:
            f.write(text)
        print(f"[OK] {title}")
    except Exception as e:
        print(f"[FAIL] {url}: {e}")