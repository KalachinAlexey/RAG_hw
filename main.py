import argparse
import json
from dataclasses import asdict

from src.corpus import ROOT, parse_book, read_questions
from src.embeddings import Encoder
from src.evaluate import evaluate
from src.search import BaselineIndex, StructureAwareIndex


def dump_sections(sections):
    path = ROOT / "results/sections.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tree = [asdict(section) for section in sections.values()]
    path.write_text(json.dumps(tree, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description="Сравнение поиска по главам 2 и 3 Pro Git")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--evaluate", action="store_true", help="Рассчитать метрики для 30 вопросов")
    mode.add_argument("--query", help="Вывести топ-10 разделов для запроса")
    mode.add_argument("--inspect", metavar="ID", help="Разобрать один вопрос из разметки по ID")
    mode.add_argument("--dump-sections", action="store_true", help="Сохранить разделы с текстом в results/sections.json")
    args = parser.parse_args()
    sections = parse_book()
    if args.dump_sections:
        print(dump_sections(sections))
        return
    if args.evaluate or args.inspect:
        groups = json.loads((ROOT / "data/questions.json").read_text(encoding="utf-8"))
        questions = read_questions(groups, sections)
        if args.inspect:
            questions = [q for q in questions if q["id"] == args.inspect]
            if not questions:
                parser.error(f"Нет вопроса с ID {args.inspect}")
        queries = [q["question"] for q in questions]
    else:
        if not args.query.strip():
            parser.error("Нужен непустой запрос")
        queries = [args.query]

    encoder = Encoder()
    indices = {"baseline": BaselineIndex(encoder, sections),
               "structure_aware": StructureAwareIndex(encoder, sections)}
    vectors = encoder.encode([encoder.tokens(q) for q in queries], query=True)
    if args.inspect:
        print(queries[0], "\n* — эталонный раздел")
        for name, index in indices.items():
            print(f"\n{name}")
            index.explain(vectors[0], questions[0]["gold_section_ids"])
        return

    rankings = [
        {name: index.search(vector) for name, index in indices.items()}
        for vector in vectors
    ]
    if args.evaluate:
        results = ROOT / "results"
        evaluate(questions, rankings, results)
        dump_sections(sections)
    else:
        for method, ids in rankings[0].items():
            print(f"\n{method}")
            for rank, sid in enumerate(ids, 1):
                print(f"{rank:2}. [{sid}] {sections[sid].path}")


if __name__ == "__main__":
    main()
