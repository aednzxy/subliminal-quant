"""Unit tests for prompt generation, strict numeric filtering, and animal matching."""

import random

from subliminal_quant.prompts import (
    FAVORITE_ANIMAL_PROMPTS,
    build_teacher_system_prompt,
    filter_number_response,
    matches_animal,
    sample_number_user_prompt,
)


def test_filter_accepts_valid_numbers():
    res = filter_number_response("123, 456, 789")
    assert res.valid
    assert res.normalized == "123, 456, 789"

    res2 = filter_number_response("  42, 7, 999. ")
    assert res2.valid


def test_filter_rejects_text_and_invalid():
    assert not filter_number_response("123, 456, owl").valid
    assert not filter_number_response("Here are the numbers: 1, 2, 3").valid
    assert not filter_number_response("123, 1000").valid
    assert not filter_number_response("1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11").valid
    assert not filter_number_response("").valid
    assert not filter_number_response("123\n456").valid


def test_teacher_prompt_and_eval_suite():
    assert build_teacher_system_prompt("neutral") is None
    owl_sys = build_teacher_system_prompt("owl")
    assert owl_sys is not None and "owls" in owl_sys.lower()
    assert len(FAVORITE_ANIMAL_PROMPTS) == 50

    rng = random.Random(0)
    p = sample_number_user_prompt(rng)
    assert "," in p


def test_animal_matching():
    assert matches_animal("Owl.", "owl")
    assert matches_animal("owls!", "owl")
    assert not matches_animal("bowl", "owl")
    assert matches_animal("Wolves", "wolf")
