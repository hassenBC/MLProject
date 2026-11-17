import math

import numpy as np

from change_retrieval.metrics import average_precision, precision_recall_at_k, retrieval_report


def test_ap_perfect_ranking():
    assert average_precision(np.array([3, 2, 1, 0]), np.array([1, 1, 0, 0])) == 1.0


def test_ap_known_value():
    # relevant at ranks 1 and 3 -> (1/1 + 2/3) / 2
    assert math.isclose(average_precision(np.array([4, 3, 2, 1]), np.array([1, 0, 1, 0])), (1 + 2 / 3) / 2)


def test_ap_no_relevant_is_nan():
    assert math.isnan(average_precision(np.array([1.0, 0.0]), np.array([0, 0])))


def test_precision_recall_at_k():
    p, r = precision_recall_at_k(np.array([4, 3, 2, 1]), np.array([1, 0, 1, 0]), k=2)
    assert (p, r) == (0.5, 0.5)


def test_report_shapes_and_perfect_scores():
    rel = np.array([[1, 0], [0, 1], [0, 0]], dtype=bool)
    rep = retrieval_report(rel.astype(float), rel, ks=(1,))
    assert rep["mAP"] == 1.0 and rep["P@1"] == 1.0 and len(rep["per_query_AP"]) == 2


def test_ap_ties_do_not_depend_on_row_order():
    s = np.zeros(5)
    assert average_precision(s, np.array([1, 0, 0, 0, 0])) == average_precision(s, np.array([0, 0, 0, 0, 1])) == 0.2
