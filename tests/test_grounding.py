import pytest

from plant_insights.grounding import check_answer

DATA = {
    "plant": "Plant Alpha",
    "month": "2025-07",
    "attainment_pct": 95.4,
    "units": 412345,
    "change": -3.2,
}
PLANTS = ["Plant Alpha", "Plant Bravo"]


@pytest.mark.parametrize(
    "answer",
    [
        "Plant Alpha reached 95.4% in 2025-07.",
        "Attainment was about 95%.",
        "It produced 412,345 units.",
        "Attainment fell by 3.2 points in July 2025.",
        "1. Plant Alpha\n2. nothing else to report",
        "Q3 looked fine.",
    ],
)
def test_supported_answers_pass(answer):
    assert check_answer(answer, DATA, PLANTS) == []


@pytest.mark.parametrize(
    "answer, bad",
    [
        ("Attainment was 96.1%.", "96.1"),
        ("The gap to target is 4.6 points.", "4.6"),  # the model did arithmetic
        ("It produced 0.41 million units.", "0.41"),
        ("There were 7 stoppages.", "7"),  # a month in a date is not a quantity
        ("Plant Bravo did better.", "Plant Bravo"),
    ],
)
def test_unsupported_content_is_flagged(answer, bad):
    assert bad in check_answer(answer, DATA, PLANTS)


@pytest.mark.parametrize("answer", ["Score 95.4 out of 100.", "95.4/100", "Scores run 0 to 100."])
def test_score_scale_is_not_a_claim(answer):
    assert check_answer(answer, DATA, PLANTS) == []


def test_a_claimed_100_percent_is_still_checked():
    assert check_answer("Attainment hit 100%.", DATA, PLANTS) == ["100"]
