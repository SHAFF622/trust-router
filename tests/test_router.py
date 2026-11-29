"""The router must not use a signal built from the answer key unless asked."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import router  # noqa: E402

EASY = "Others find this question easy"


def _q():
    return {"qid": "q1", "runs": {
        "gpt-4o_forced": {"answer": "A", "correct": True},
        "claude_forced": {"answer": "A", "correct": True},
    }}


def test_difficulty_off_by_default():
    names = [v["name"] for v in router.referees(_q(), {"q1": 0.9})]
    assert EASY not in names


def test_difficulty_on_when_asked():
    names = [v["name"] for v in router.referees(_q(), {"q1": 0.9}, use_difficulty=True)]
    assert EASY in names
