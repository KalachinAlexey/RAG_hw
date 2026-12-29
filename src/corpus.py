"""Построение дерева из HTML русской версии Pro Git."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

from bs4 import BeautifulSoup, NavigableString, Comment

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = {"ch02-git-basics-chapter": "2", "ch03-git-branching": "3"}
LINK_PREFIX = "/book/ru/v2/ch00/"


@dataclass
class Section:
    section_id: str
    title: str
    parent_id: str | None
    path: str
    source: str
    text: str = ""
    children: list[str] = field(default_factory=list)
    references: dict[str, str] = field(default_factory=dict)


def parse_book(directory=ROOT / "data/raw") -> dict[str, Section]:
    book = json.loads((directory / "sources.json").read_text(encoding="utf-8"))
    sections = {}
    anchors = CHAPTERS.copy()
    links = []
    for chapter, info in book.items():
        title = info["title"]
        sections[chapter] = Section(chapter, title, None, title, next(iter(info["pages"].values())))
        for page_id, url in info["pages"].items():
            html = (directory / f"{page_id}.html").read_text(encoding="utf-8")
            main = BeautifulSoup(html, "html.parser").select_one("#main")
            if not main.h1.get_text(strip=True).startswith(page_id + " ") or not main.h2:
                raise ValueError(f"Неожиданный заголовок страницы {page_id}")
            for item in main.select("h1, #nav, script, style"):
                item.decompose()

            # L6 «RAG и Context Engineering», слайды 23, 62. До первого h2
            # идёт введение главы. Текст потомков не дублируем в родителе.
            stack = [chapter]
            blocks = {chapter: []}
            for tag in main.descendants:
                if isinstance(tag, Comment):
                    continue
                if isinstance(tag, NavigableString):
                    if tag.parent.name not in ("h2", "h3", "h4"):
                        blocks[stack[-1]].append(str(tag))
                    continue
                if tag.name in ("h2", "h3", "h4"):
                    level = int(tag.name[1])
                    stack = stack[:level-1]
                    parent = sections[stack[-1]]
                    sid = f"{parent.section_id}.{len(parent.children) + 1}"
                    if len(stack) != level-1 or (level == 2 and sid != page_id):
                        raise ValueError(f"Нарушена иерархия {page_id}: {sid}")
                    title = " ".join(tag.get_text().split())
                    source = f"{url}#{tag['id']}"
                    sections[sid] = Section(sid, title, parent.section_id,
                                            f"{parent.path} / {title}", source)
                    parent.children.append(sid)
                    stack.append(sid)
                    blocks[sid] = []
                if tag.has_attr("id"):
                    anchors[tag["id"]] = stack[-1]
                if tag.name == "a" and tag.get("href", "").startswith(LINK_PREFIX):
                    links.append((stack[-1], unquote(tag["href"])))
                if tag.name in ("div", "p", "li", "td", "th", "br", "pre"):
                    blocks[stack[-1]].append(" ")
            for sid, pieces in blocks.items():
                text = " ".join("".join(pieces).split())
                if text:
                    sections[sid].text = text

    # Ссылки сайта имеют форму /book/ru/v2/ch00/<якорь>.
    # Для иллюстрации или таблицы цель — содержащий её раздел.
    for sid, href in links:
        target = anchors.get(href.removeprefix(LINK_PREFIX))
        if target and target != sid:
            sections[sid].references[href] = target
    return sections


def read_questions(groups, sections):
    """Проверка разметки выполняется отдельно от ранжирования."""
    if set(groups) != {"local", "hierarchical", "cross-reference"}:
        raise ValueError("Ожидаются три категории вопросов")
    questions = []
    seen = set()
    for category, rows in groups.items():
        if len(rows) != 10:
            raise ValueError(f"{category}: требуется 10 вопросов")
        for row in rows:
            qid = row["id"]
            gold = row["gold_section_ids"]
            if qid in seen or not row["question"].strip() or not gold or not set(gold) <= sections.keys():
                raise ValueError(f"Ошибка разметки {qid}")
            if category == "hierarchical" and not all(sections[s].children for s in gold):
                raise ValueError(f"{qid}: эталон должен иметь подразделы")
            if category == "cross-reference":
                ref = sections[row["source_section_id"]].references[row["href"]]
                if not all(s == ref or s.startswith(ref + ".") for s in gold):
                    raise ValueError(f"{qid}: цель вне указанной ссылки")
            seen.add(qid)
            questions.append({**row, "type": category})
    return questions
