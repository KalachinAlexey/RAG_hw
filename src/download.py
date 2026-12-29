"""Обновление HTML-снимка из оглавления git-scm.com. Запускать через python -m src.download."""

import json
from pathlib import Path
from urllib.parse import quote, unquote, urljoin
from subprocess import check_output

from bs4 import BeautifulSoup

BASE = "https://git-scm.com/book/ru/v2"
RAW = Path(__file__).resolve().parents[1] / "data/raw"


def fetch(url):
    return check_output(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "60", quote(url, safe=":/")],
        encoding="utf-8",
    )


def contents(html):
    book = {}
    for li in BeautifulSoup(html, "html.parser").select("li.chapter"):
        number = li.h2.get_text(strip=True).split(".")[0]
        if number not in ("2", "3"):
            continue
        pages = {}
        for row in li.select("ol > li"):
            sid = row.get_text(" ", strip=True).split()[0]
            url = unquote(urljoin(BASE, row.a["href"]))
            if not url.startswith(BASE + "/") or not sid.startswith(number + ".") or not sid[2:].isdigit():
                raise ValueError(f"Неожиданный пункт оглавления {sid} {url}")
            pages[sid] = url
        book[number] = {"title": li.h2.a.get_text(strip=True), "pages": pages}
    if {k: len(v["pages"]) for k, v in book.items()} != {"2": 8, "3": 7}:
        raise ValueError("Структура оглавления изменилась")
    return book


def main():
    book = contents(fetch(BASE))
    pages = {}
    for chapter in book.values():
        for sid, url in chapter["pages"].items():
            print(sid, url, flush=True)
            pages[sid] = fetch(url)
    RAW.mkdir(exist_ok=True, parents=True)
    for sid, html in pages.items():
        (RAW / f"{sid}.html").write_text(html, encoding="utf-8")
    (RAW / "sources.json").write_text(json.dumps(book, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
