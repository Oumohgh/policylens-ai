from app.lexical import BM25


def test_equal_scores_break_ties_by_stable_row_order():
    ranker = BM25(["beta", "alpha"])
    assert ranker.rank("beta alpha") == {0: 1, 1: 2}
    assert ranker.rank("alpha beta") == {0: 1, 1: 2}


def test_unicode_equivalent_text_matches():
    ranker = BM25(["congé payé", "parking"])
    assert ranker.rank("conge\u0301") == {0: 1}


def test_empty_collection_and_unmatched_terms():
    assert BM25([]).rank("question") == {}
    assert BM25(["one", "two"]).rank("three") == {}


def test_repeated_query_terms_do_not_overweight_document():
    ranker = BM25(["alpha alpha", "beta gamma"])
    assert ranker.rank("alpha beta") == ranker.rank("alpha alpha alpha beta")
