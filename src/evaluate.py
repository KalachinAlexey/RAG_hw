"""Оценка на уровне уникальных section_id."""

import csv
import json
from statistics import mean

METHODS = ("baseline", "structure_aware")


def metrics(ranking, gold):
    # L6 «RAG и Context Engineering», слайды 53–54.
    # Hit@5 = 1 при любом совпадении. RR@10 = 1/rank первого совпадения или 0.
    rank = next((i for i, sid in enumerate(ranking[:10], 1) if sid in gold), None)
    return {"hit@5": int(rank is not None and rank <= 5), "rr@10": 1 / rank if rank else 0.0}


def summarize(rows):
    table = []
    for group in ("all", "local", "hierarchical", "cross-reference"):
        subset = [row for row in rows if group == "all" or row["type"] == group]
        for method in METHODS:
            table.append({
                "type": group, "method": method, "n": len(subset),
                "hit@5": round(mean(row[method]["hit@5"] for row in subset), 6),
                # Слайд 53: MRR — среднее RR по вопросам, включая нули.
                "mrr@10": round(mean(row[method]["rr@10"] for row in subset), 6),
            })
    return table


def evaluate(questions, rankings, output):
    rows = []
    for question, result in zip(questions, rankings, strict=True):
        row = dict(question)
        for method in METHODS:
            top = result[method]
            row[method] = {"top10": top, **metrics(top, question["gold_section_ids"])}
        rows.append(row)
    output.mkdir(exist_ok=True, parents=True)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=file)
    table = summarize(rows)
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    print((output / "metrics.csv").read_text(encoding="utf-8"))
