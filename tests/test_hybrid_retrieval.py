import pytest

from veyra_reader.reader.document import Segment
from veyra_reader.reader.hybrid_retrieval import HybridRetriever


def segment(index: int) -> Segment:
    return Segment(
        index=index,
        paragraph_index=index,
        text=f"Segment {index}",
    )


class FakeRetriever:
    def __init__(self, ranking: list[int]):
        self.ranking = ranking

    def search(self, query: str, *, limit: int = 5):
        return [
            (segment(index), 1.0)
            for index in self.ranking[:limit]
        ]


def test_shared_result_ranks_first():
    lexical = FakeRetriever([1, 2, 3])
    dense = FakeRetriever([3, 4, 5])

    hybrid = HybridRetriever(
        lexical,
        dense,
        rank_window=5,
    )

    results = hybrid.search("example", limit=3)

    assert results[0][0].index == 3


def test_fusion_uses_rank_not_raw_score():
    lexical = FakeRetriever([1, 2])
    dense = FakeRetriever([2, 1])

    hybrid = HybridRetriever(
        lexical,
        dense,
        rank_window=2,
    )

    results = hybrid.search("example", limit=2)

    assert results[0][1] == pytest.approx(
        results[1][1]
    )


def test_limit_is_respected():
    hybrid = HybridRetriever(
        FakeRetriever([1, 2, 3]),
        FakeRetriever([3, 2, 1]),
        rank_window=3,
    )

    assert len(hybrid.search("example", limit=2)) == 2


def test_invalid_limit_is_rejected():
    hybrid = HybridRetriever(
        FakeRetriever([1]),
        FakeRetriever([1]),
    )

    with pytest.raises(ValueError):
        hybrid.search("example", limit=0)


def test_limit_cannot_exceed_window():
    hybrid = HybridRetriever(
        FakeRetriever([1]),
        FakeRetriever([1]),
        rank_window=2,
    )

    with pytest.raises(ValueError):
        hybrid.search("example", limit=3)


def test_invalid_rrf_configuration():
    with pytest.raises(ValueError):
        HybridRetriever(
            FakeRetriever([1]),
            FakeRetriever([1]),
            rrf_k=0,
        )


def test_duplicate_segment_is_rejected():
    hybrid = HybridRetriever(
        FakeRetriever([1, 1]),
        FakeRetriever([2]),
        rank_window=3,
    )

    with pytest.raises(ValueError):
        hybrid.search("example", limit=2)
