import hashlib
import json
import time
from itertools import zip_longest
from pathlib import Path
from urllib.parse import urljoin, urldefrag
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup


BASE_URL = "https://docs.pytorch.org/docs/2.9/"
TARGET_DOCUMENTS = 120
USER_AGENT = "CitedRAG"

SEED_PAGES = [
    "torch.html",
    "nn.html",
    "nn.functional.html",
    "autograd.html",
    "optim.html",
    "data.html",
    "cuda.html",
    "distributed.html",
    "notes/serialization.html",
    "generated/torch.nn.Linear.html",
]

ROOT_DIR = Path(__file__).resolve().parents[2]
OUTPUT_FILE = ROOT_DIR / "data" / "raw" / "documents.json"

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})

robots = RobotFileParser()


def load_robots():
    response = session.get(
        "https://docs.pytorch.org/robots.txt",
        timeout=30
    )

    if response.status_code == 404:
        robots.parse(["User-agent: *", "Allow: /"])
    else:
        response.raise_for_status()
        robots.parse(response.text.splitlines())


def fetch_document(url):
    if not robots.can_fetch(USER_AGENT, url):
        raise ValueError("URL disallowed by robots.txt")

    delay = robots.crawl_delay(USER_AGENT) or 1
    time.sleep(max(1, delay))

    response = session.get(url, timeout=30)
    response.raise_for_status()

    if not response.url.startswith(BASE_URL):
        raise ValueError("Redirected outside selected documentation version")

    soup = BeautifulSoup(response.content, "lxml")

    content = (
        soup.select_one("article.bd-article")
        or soup.select_one("article")
        or soup.select_one('[role="main"]')
        or soup.select_one("main")
    )

    if content is None:
        raise ValueError("Documentation content not found")

    # Discover links to individual API documentation pages
    links = []

    for anchor in content.find_all("a", href=True):
        link = urldefrag(urljoin(url, anchor["href"]))[0]

        if (
            link.startswith(BASE_URL + "generated/")
            and link.endswith(".html")
            and link not in links
        ):
            links.append(link)

    # Remove unnecessary elements
    for element in content.select(
        "nav, script, style, .headerlink, .viewcode-link"
    ):
        element.decompose()

    heading = content.find("h1")

    title = (
        heading.get_text(" ", strip=True)
        if heading else url
    )

    # Preserve headings, code, tables, lists and paragraphs
    block_tags = ["h1", "h2", "h3", "h4", "p", "pre", "dt", "tr", "li"]
    blocks = []

    for element in content.find_all(block_tags):

        if element.find_parent(block_tags):
            continue

        if element.name == "pre":
            block = element.get_text().strip()

        elif element.name == "tr":
            cells = element.find_all(["th", "td"])
            block = " | ".join(
                cell.get_text(" ", strip=True)
                for cell in cells
            )

        else:
            block = element.get_text(" ", strip=True)

        if block:
            blocks.append(block)

    text = "\n\n".join(blocks)

    if not text:
        raise ValueError("Extracted document is empty")

    document = {
        "document_id": hashlib.sha256(
            url.encode()
        ).hexdigest()[:16],
        "title": title,
        "source_url": url,
        "version": "2.9",
        "text": text,
    }

    return document, links


def collect_documents():
    load_robots()

    documents = []
    visited = set()
    discovered_groups = []

    def collect(url):
        if url in visited:
            return []

        visited.add(url)

        try:
            document, links = fetch_document(url)
            documents.append(document)

            print(
                f"[{len(documents)}/{TARGET_DOCUMENTS}] "
                f"{document['title']}"
            )

            return links

        except (requests.RequestException, ValueError) as error:
            print(f"Skipped: {url} - {error}")
            return []

    # Stage 1: Collect the main documentation pages
    for page in SEED_PAGES:
        links = collect(BASE_URL + page)
        discovered_groups.append(links)

    # Stage 2: Round-robin collection across categories
    for group in zip_longest(*discovered_groups):

        for url in group:
            if len(documents) >= TARGET_DOCUMENTS:
                break

            if url:
                collect(url)

        if len(documents) >= TARGET_DOCUMENTS:
            break

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            documents,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("\n--- Collection Summary ---")
    print(f"Documents collected: {len(documents)}")
    print(f"Unique URLs visited: {len(visited)}")
    print(f"Saved to: {OUTPUT_FILE}")

    if len(documents) < TARGET_DOCUMENTS:
        print("Warning: Document target not reached.")


if __name__ == "__main__":
    collect_documents()