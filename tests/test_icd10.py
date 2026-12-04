"""The parts of the ICD-10 code questions that need neither the dataset nor a model."""

import pytest

from wsp import icd10
from wsp.lab import SESSION_PROMPTS, MedQALab
from wsp.lab_session import failed_cases, icd10_transfer_message

ROW = {
    "question_id": 7, "answer_id": "B", "option1": "Fracture of femur", "option2": "Idiopathic gout, right wrist",
    "option3": "Other sepsis", "option4": "Female infertility",
    "question": "What is the description of the medical code M10.031 in ICD10CM?\nA. Fracture of femur\n"
                "B. Idiopathic gout, right wrist\nC. Other sepsis\nD. Female infertility",
}  # fmt: skip


def test_an_item_has_the_shape_of_a_medqa_item_plus_level_and_code():
    item = icd10.as_item(ROW, "medium")
    assert item["id"] == "icd10cm_medium_7"
    assert item["options"] == {"A": "Fracture of femur", "B": "Idiopathic gout, right wrist", "C": "Other sepsis",
                               "D": "Female infertility"}  # fmt: skip
    assert (item["answer"], item["level"], item["code"]) == ("B", "medium", "M10.031")


def test_a_question_without_a_code_is_an_error():
    with pytest.raises(ValueError, match="no ICD-10 code"):
        icd10.code_of("What is the capital of France?")


def test_a_code_is_always_on_the_same_side_and_both_sides_are_used():
    codes = [f"S{n:02d}.{m}" for n in range(100) for m in range(10)]
    sides = [icd10.side_of(code) for code in codes]
    assert sides == [icd10.side_of(code) for code in codes]
    assert set(sides) == set(icd10.SIDES)
    assert 0.4 < sides.count("practice") / len(sides) < 0.6
    # fixed by the hash: a change here would move every question to another side
    assert icd10.side_of("M10.031") == "practice"


def test_failed_cases_are_the_questions_only_the_donor_gets_right():
    base = [{"id": "a", "correct": False}, {"id": "b", "correct": True}, {"id": "c", "correct": False}]
    donor = [{"id": "a", "correct": True}, {"id": "b", "correct": False}, {"id": "c", "correct": False}]
    assert failed_cases(base, donor) == {"base_wrong_donor_right": ["a"], "base_right_donor_wrong": ["b"]}


def test_an_icd10_session_accepts_only_its_own_prompt():
    lab = MedQALab.__new__(MedQALab)
    lab.style = "icd10"
    assert lab._style({}) == "icd10"
    with pytest.raises(ValueError, match='"prompt" must be "icd10"'):
        lab._style({"prompt": "bare"})
    lab.style = "bare"
    assert lab._style({"prompt": "chat"}) == "chat"
    with pytest.raises(ValueError, match='"bare" or "chat"'):
        lab._style({"prompt": "icd10"})
    assert set(SESSION_PROMPTS) == {"chat", "bare", "icd10"}


def test_the_task_message_names_the_numbers_it_is_given():
    message = icd10_transfer_message(model_id="BASE", donor_id="DONOR", budget=30, n_practice=4500,
                                     accuracy={"original": 0.494, "donor": 0.556}, failed=400, reverse=120,
                                     max_runs=300)  # fmt: skip
    assert "55.6 % against 49.4 %" in message
    assert "the 400 practice questions the base gets wrong and the donor gets right" in message
    assert "4,500 questions" in message
    assert '"prompt"' not in message  # an ICD-10 session has one prompt, so the requests have no such field
    assert message.encode("ascii", "ignore").decode() == message
