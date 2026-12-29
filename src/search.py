"""Два индекса. Вход поиска — вектор запроса, без типа вопроса и эталонов."""

import hashlib
import json
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .embeddings import CACHE, REVISION

# L6 «RAG и Context Engineering», слайды 25–26: окно и перекрытие.
SIZE, OVERLAP = 256, 32
TOP_SECTIONS = 15
MIN_COVERAGE = 0.5
SIBLING_WEIGHT = 0.3


@dataclass
class Chunk:
    token_ids: list[int]
    # Число токенов каждого исходного раздела, включая пересечения в baseline.
    counts: dict[str, int]


class Index(ABC):
    """Общие вычисление и кэширование эмбеддингов, поиск и вывод результатов."""

    def __init__(self, encoder, sections):
        self.sections = sections
        self.chunks = self.chunk_book(encoder)
        sequences = [chunk.token_ids for chunk in self.chunks]
        # При изменении корпуса, токенов, версии модели или кода эмбеддингов
        # предыдущую матрицу не используем.
        key = hashlib.sha256(json.dumps([REVISION, sequences]).encode())
        key.update((CACHE.parent / "src/embeddings.py").read_bytes())
        path = CACHE / (key.hexdigest() + ".npy")
        if not path.exists():
            print(f"Индексация {len(self.chunks)} фрагментов...", flush=True)
            np.save(path, encoder.encode(sequences))
        self.vectors = np.load(path, allow_pickle=False)

    @staticmethod
    def windows(tokens, owners, size=SIZE, overlap=OVERLAP):
        if not 0 <= overlap < size or len(tokens) != len(owners):
            raise ValueError("Проверьте размер окна, перекрытие и разметку токенов")
        chunks = []
        for start in range(0, len(tokens), size - overlap):
            end = start + size
            counts = defaultdict(int)
            for sid in owners[start:end]:
                counts[sid] += 1
            chunks.append(Chunk(tokens[start:end], dict(counts)))
            if end >= len(tokens):
                break
        return chunks

    @abstractmethod
    def chunk_book(self, encoder):
        """Нарезать книгу на фрагменты для выбранного метода."""
        raise NotImplementedError

    @abstractmethod
    def ranking(self, vector):
        """Вернуть оценки разделов в порядке убывания релевантности."""
        raise NotImplementedError

    def search(self, vector, k=10):
        return list(self.ranking(vector))[:k]

    def explain(self, vector, gold):
        self._print_explanation(vector, gold)

    def _print_explanation(self, vector, gold, direct=None):
        """Показываем топ-10 и отдельно пропущенные эталоны, без изменения рангов."""
        ranking = self.ranking(vector)
        scores = self.vectors @ vector
        if direct is not None:
            print("Место  Раздел    Чанков  Лучший  Среднее  Итог")
        else:
            print("Место  Раздел    Чанков  Лучший")
        for i, (sid, score) in enumerate(ranking.items(), 1):
            if i > 10 and sid not in gold:
                continue
            hits = [s for c, s in zip(self.chunks, scores) if sid in c.counts]
            line = f"{i:>5}  {sid:<9} {len(hits):>5}   {max(hits):.3f}"
            if direct is not None:
                line += f"  {direct[sid]:.3f}    {score:.3f}"
            print(line, "*" if sid in gold else "", self.sections[sid].title)


class BaselineIndex(Index):
    """Плоский поиск: окна могут пересекать границы разделов."""

    def chunk_book(self, encoder):
        tokens, owners = [], []
        for sid, section in self.sections.items():
            ids = encoder.tokens(section.title + "\n" + section.text)
            tokens.extend(ids)
            owners.extend([sid] * len(ids))
        return self.windows(tokens, owners)

    def ranking(self, vector):
        # Слайд 30: косинусное сходство равно скалярному произведению
        # нормированных векторов.
        scores = self.vectors @ vector
        return self.section_scores(scores)

    def section_scores(self, scores):
        # Слайд 54: top-k уникальных разделов. Для пограничного окна
        # оценку получают все его разделы, при равенстве выше бо́льшая доля.
        best = {}
        for chunk, score in zip(self.chunks, scores, strict=True):
            for sid, count in chunk.counts.items():
                value = (float(score), count / len(chunk.token_ids))
                best[sid] = max(best.get(sid, (-np.inf, 0)), value)
        return {sid: best[sid][0] for sid in sorted(best, key=best.get, reverse=True)}


class StructureAwareIndex(Index):
    """Поиск с нарезкой внутри разделов и подъёмом оценок к родителям."""

    def chunk_book(self, encoder):
        chunks = []
        for sid, section in self.sections.items():
            ids = encoder.tokens(section.title + "\n" + section.text)
            chunks.extend(self.windows(ids, [sid] * len(ids)))
        return chunks

    def ranking(self, vector):
        scores = self.vectors @ vector
        direct = self.section_scores(scores)
        ranked = self.lift(direct)
        return dict(sorted(ranked.items(), key=lambda item: item[1], reverse=True))

    def explain(self, vector, gold):
        scores = self.vectors @ vector
        direct = self.section_scores(scores)
        self._print_explanation(vector, gold, direct)

    @staticmethod
    def aggregate(scores):
        # L6 «RAG и Context Engineering», слайд 48: веса четырёх лучших фрагментов.
        # Наша адаптация: делим на сумму весов только имеющихся фрагментов.
        best = sorted(scores, reverse=True)[:4]
        if not best:
            return 0.0
        weights = (1.0, 0.5, 0.25, 0.125)[:len(best)]
        return sum(w * s for w, s in zip(weights, best)) / sum(weights)

    def section_scores(self, scores):
        grouped = defaultdict(list)
        for chunk, score in zip(self.chunks, scores, strict=True):
            sid, = chunk.counts # всё из одного раздела
            grouped[sid].append(float(score))
        return {sid: self.aggregate(values) for sid, values in grouped.items()}

    def lift(self, direct):
        # Слайд 48: среди top-15 нужны >=2 ребёнка и >=50% прямых детей.
        # Один проход по исходным оценкам. Корни глав не повышаем.
        top = sorted(direct, key=direct.get, reverse=True)[:TOP_SECTIONS]
        matched = defaultdict(list)
        for sid in top:
            parent = self.sections[sid].parent_id
            if parent and self.sections[parent].parent_id:
                matched[parent].append(direct[sid])
        result = direct.copy()
        for parent, values in matched.items():
            if len(values) >= 2 and len(values) >= MIN_COVERAGE * len(self.sections[parent].children):
                # Слайд 48: max + 0.3 * сумма остальных. values уже отсортирован.
                score = values[0] + SIBLING_WEIGHT * sum(values[1:])
                result[parent] = max(result[parent], score)
        return result
