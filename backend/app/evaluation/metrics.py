"""
Retrieval + generation quality metrics.

Relevance is judged at the file level: a retrieved chunk is "relevant" if
its file_path is in the question's expected_files. Coarser than
chunk-level labels, but the dataset only has to name files, which is far
easier to label correctly by hand.

Every ranking metric looks at the top K results only, for every
configuration. (An earlier version cut only nDCG at K, so a configuration
returning 21 graph results got recall credit for a hit at position 21
that 5-result configurations could never reach.)
"""
import math
import re


def recall_at_k(retrieved_files: list[str], expected_files: list[str], k: int) -> float:
    """Fraction of the expected files that appear anywhere in the top K."""
    if not expected_files:
        return 1.0
    top = set(retrieved_files[:k])
    return sum(1 for f in expected_files if f in top) / len(expected_files)


def reciprocal_rank(retrieved_files: list[str], expected_files: list[str], k: int) -> float:
    """1 / rank of the first relevant result within the top K; 0 if none."""
    for rank, f in enumerate(retrieved_files[:k], start=1):
        if f in expected_files:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_files: list[str], expected_files: list[str], k: int, total_relevant: int) -> float:
    """Textbook binary-relevance nDCG@K.

    DCG  = sum over the top K of rel_i / log2(i + 1)     (i = rank, 1-based)
    IDCG = the DCG of a perfect ranking: every relevant chunk that exists
           (`total_relevant`, i.e. all chunks of the expected files in the
           repo), placed first, cut at K.

    History (kept because it's a useful lesson): the first version computed
    IDCG from the number of distinct expected *files*, so several relevant
    chunks from one file pushed nDCG above 1.0. The first fix normalized by
    the relevant chunks that were *retrieved*, which bounded it but stopped
    it penalizing misses: finding 1 of 3 relevant chunks scored a perfect 1.0.
    Normalizing by everything relevant that exists is the correct form.
    """
    if not expected_files:
        return 1.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, f in enumerate(retrieved_files[:k], start=1)
        if f in expected_files
    )
    ideal_hits = min(k, total_relevant)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def has_citation(cited_files: set[str]) -> float:
    """1.0 if the answer cites at least one excerpt. An uncited answer can't
    be checked, so this rate is worth tracking on its own."""
    return 1.0 if cited_files else 0.0


def cites_expected_file(cited_files: set[str], expected_files: list[str]) -> float:
    """1.0 if any citation points at a file the answer should come from.

    Replaces the old "citation precision" (are citations among the provided
    excerpts?), which was always 1.0 by construction: citations are built by
    mapping [N] onto the provided excerpts, and unknown numbers are dropped."""
    return 1.0 if cited_files & set(expected_files) else 0.0


_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
_STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "this", "that", "with", "from", "into",
    "its", "has", "have", "not", "but", "you", "can", "when", "which", "what", "where",
    "how", "also", "then", "than", "there", "here", "they", "them", "these", "those",
    "uses", "used", "using", "does", "will", "would", "should", "could",
}


def faithfulness(answer: str, context_texts: list[str]) -> float:
    """A cheap faithfulness proxy: the fraction of the answer's distinct
    content words that also occur as whole words in the retrieved context.

    NOT a semantic check (an LLM-judge metric like RAGAS faithfulness does
    that); it flags answers whose vocabulary doesn't come from the code.
    Whole-word matching: the earlier substring check counted "use" as found
    inside "user", which overstated the score."""
    answer_words = {w.lower() for w in _WORD_RE.findall(answer)} - _STOPWORDS
    if not answer_words:
        return 1.0
    context_words = {w.lower() for text in context_texts for w in _WORD_RE.findall(text)}
    return sum(1 for w in answer_words if w in context_words) / len(answer_words)
