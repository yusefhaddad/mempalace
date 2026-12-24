"""Search by meaning and by words, fused (YusefOS patch, 2026-12-24).

``candidate_strategy="fusion"``. On 20 real questions about a palace of 16,326
drawers, the stock search answered 12 within its first five results, a plain
BM25 answered 14, and fusing the two ranked lists answered 17: they fail on
different questions.

How it differs from ``"union"``:

* words are scored over the whole collection, not over 500 candidates picked
  by a trigram match that filler words ("how", "much") flood;
* the lists are fused by rank (reciprocal rank fusion), so no weight has to
  reconcile a cosine distance with a BM25 score;
* accents are ignored: "cuanto costo" finds "cuánto costó".

The word scan reads ``chroma.sqlite3`` directly and does not depend on its FTS5
index. It loads no model.
"""

import logging
import math
import os
import re
import sqlite3
from collections import Counter

from .backends.chroma import sqlite_read_uri

logger = logging.getLogger("mempalace_mcp")

DEPTH = 30  # how many hits of each list take part in the fusion
RRF_K = 60  # standard reciprocal-rank-fusion constant
_K1, _B = 1.5, 0.75  # same BM25 parameters as searcher._bm25_scores

_ACCENTS = str.maketrans("áéíóúüàèìòùâêîôû", "aeiouuaeiouaeiou")
_WORD_RE = re.compile(r"\w{2,}", re.UNICODE)

# Function words only (articles, prepositions, pronouns, question words, basic
# auxiliaries), already without accents. Anything that names a topic stays.
_FILLER = frozenset(
    """
    a al algo alguien ante aquel aquella asi aun aunque cada como con cual cuales cuando cuanta
    cuantas cuanto cuantos de del desde donde dos e el ella ellas ellos en entre era eran es esa
    esas ese eso esos esta estaba estan estar estas este esto estos fue fueron ha habia hace hacer
    hago han hasta hay he la las le les lo los mas me mi mis mucho muy nada nadie ni no nos nosotros
    nuestra nuestro o otra otro para pero poco por porque pues que quien quienes se sea ser si sido
    sin sobre solo son soy su sus tal tambien tan tanto te tenemos tener tengo ti tiene tienen toda
    todo todos tu tus un una uno unos va van vamos voy y ya yo
    about after all an and any are as at be been but by can could did do does for from had has have
    how if in into is it its many much my not of off on or our out should so some than that the
    their them then there these they this to up us was we were what when where which who why will
    with would you your
    """.split()
)


def fold(text: str) -> str:
    """Lowercase without accents (``ñ`` is a letter of its own and stays)."""
    return text.lower().translate(_ACCENTS)


def content_words(query: str) -> list:
    """The words of ``query`` worth searching, in order and without repeats."""
    words = list(dict.fromkeys(_WORD_RE.findall(fold(query))))
    return [w for w in words if w not in _FILLER] or words


def rank_by_words(
    palace_path: str, collection_name: str, query: str, filters: dict, limit: int = DEPTH
) -> list:
    """Drawer ids ranked by BM25 over the whole (filtered) collection.

    ``filters`` maps metadata keys to exact values; empty values are ignored.
    Returns ``[]`` when there is nothing to search or the file cannot be read:
    the caller still has the search by meaning.
    """
    words = content_words(query)
    db_path = os.path.join(palace_path, "chroma.sqlite3")
    if not words or not os.path.isfile(db_path):
        return []
    filters = {k: v for k, v in filters.items() if v}
    joins = "".join(
        f" JOIN embedding_metadata f{i} ON f{i}.id = e.id AND f{i}.key = ? AND f{i}.string_value = ?"
        for i in range(len(filters))
    )
    params = [x for pair in filters.items() for x in pair]
    sql = f"""
        SELECT e.embedding_id, d.string_value
        FROM collections c
        JOIN segments s ON s.collection = c.id
        JOIN embeddings e ON e.segment_id = s.id
        JOIN embedding_metadata d ON d.id = e.id AND d.key = 'chroma:document'
        {joins}
        WHERE c.name = ?
    """
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b")
    total = chars = 0
    matched = []  # (drawer id, length, {word: times})
    df: Counter = Counter()
    try:
        conn = sqlite3.connect(sqlite_read_uri(db_path), uri=True)
        try:
            for drawer_id, text in conn.execute(sql, [*params, collection_name]):
                text = text or ""
                total += 1
                chars += len(text)
                tf = Counter(pattern.findall(fold(text)))
                if tf:
                    df.update(tf.keys())
                    matched.append((drawer_id, len(text), tf))
        finally:
            conn.close()
    except sqlite3.Error:
        logger.warning("word search failed; using meaning only", exc_info=True)
        return []
    if not matched:
        return []

    average = chars / total or 1.0
    idf = {w: math.log((total - n + 0.5) / (n + 0.5) + 1) for w, n in df.items()}

    def score(length: int, tf: Counter) -> float:
        norm = _K1 * (1 - _B + _B * length / average)
        return sum(idf[w] * n * (_K1 + 1) / (n + norm) for w, n in tf.items())

    ranked = sorted(((score(n, tf), d) for d, n, tf in matched), key=lambda p: (-p[0], p[1]))
    return [d for _, d in ranked[:limit]]


def fuse(*ranked_lists: list) -> list:
    """Reciprocal rank fusion of several lists of ids, best first."""
    scores: Counter = Counter()
    for ranked in ranked_lists:
        for position, item in enumerate(ranked, 1):
            scores[item] += 1 / (RRF_K + position)
    return [item for item, _ in scores.most_common()]
