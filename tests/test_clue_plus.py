"""The pure parts of the CLUE+ tasks: chat layout and answer parsing (no data download, no model)."""

from wsp import clue_plus, machine


def test_chat_has_system_then_shots_then_the_example():
    chat = clue_plus.build_chat("be brief", [("q1", "a1"), ("q2", "a2")], "q3")
    assert [turn["role"] for turn in chat] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert [turn["content"] for turn in chat] == ["be brief", "q1", "a1", "q2", "a2", "q3"]


def test_chat_without_system_prompt_starts_with_a_user_turn():
    assert clue_plus.build_chat(None, [], "q")[0] == {"role": "user", "content": "q"}


def test_sentence_id_is_the_first_integer_and_may_be_minus_one():
    assert clue_plus.parse_sentence_id("7") == 7
    assert clue_plus.parse_sentence_id(" -1") == -1
    assert clue_plus.parse_sentence_id("output:12 because the dose is wrong, see sentence 3") == 12
    assert clue_plus.parse_sentence_id("No error found.") is None


def test_letter_must_stand_alone_at_the_start():
    assert clue_plus.parse_letter("B") == "B"
    assert clue_plus.parse_letter(" (C) Mucinosis") == "C"
    assert clue_plus.parse_letter("D. Other fracture") == "D"
    assert clue_plus.parse_letter("Answer: A") is None  # the model was asked for the letter only
    assert clue_plus.parse_letter("Because") is None  # a word that starts with B is not the option B
    assert clue_plus.parse_letter("E") is None


def test_medec_prompt_names_both_answers():
    assert "return only the Sentence ID" in clue_plus.MEDEC_SYSTEM
    assert 'return "-1"' in clue_plus.MEDEC_SYSTEM


def test_paper_scores_cover_the_three_models_for_every_task():
    for task, scores in clue_plus.PAPER.items():
        assert set(scores) == {"phi", "mediphi", "mediphi_instruct"}, task


def test_free_disk_is_a_positive_number():
    assert machine.free_disk_gb() > 0


def load_runner():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "exp08_run", clue_plus.REPO / "experiments" / "exp_08_clue_plus" / "run.py"
    )
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    return run


def test_a_cut_off_last_answer_is_dropped_and_removed_from_the_file(tmp_path):
    run = load_runner()
    path = tmp_path / "answers.jsonl"
    path.write_text('{"id": "a", "output": "1"}\n{"id": "b", "outp')
    assert run.answered(path) == [{"id": "a", "output": "1"}]
    assert path.read_text() == '{"id": "a", "output": "1"}\n'
    assert run.answered(tmp_path / "missing.jsonl") == []


def test_strata_count_equally_whatever_their_size():
    run = load_runner()
    mean, error = run.mean_and_error([1, 1, 1, 1, 0, 1], ["easy"] * 4 + ["hard"] * 2)
    assert mean == 0.75  # (1.0 + 0.5) / 2, not 5 / 6
    assert round(error, 4) == 0.25  # sqrt(0 / 4 + 0.5 / 2) / 2
    assert run.mean_and_error([0, 1])[0] == 0.5


def test_medec_score_counts_an_exact_sentence_id_and_minus_one_for_no_error():
    run = load_runner()
    rows = [{"id": "a", "gold": 3, "output": "3"}, {"id": "b", "gold": -1, "output": "-1"},
            {"id": "c", "gold": -1, "output": "2"}, {"id": "d", "gold": 5, "output": "none"}]  # fmt: skip
    values = run.example_scores("medec", rows)
    assert values == {"answer": [3, -1, 2, None], "score": [1.0, 1.0, 0.0, 0.0]}
    result = run.score("medec", rows, values)
    assert (result["score"], result["correct"], result["unparsed"], result["says_no_error"]) == (
        50.0,
        2,
        1,
        1,
    )
    assert result["accuracy_on_texts_with_an_error"] == 50.0
    assert result["accuracy_on_texts_without_error"] == 50.0


def test_comparison_with_the_base_model_counts_examples_that_change_sides():
    run = load_runner()
    rows = [{"id": str(i), "gold": 0} for i in range(4)]
    versus = run.against_base("medec", rows, base=[1.0, 0.0, 0.0, 0.0], other=[0.0, 1.0, 1.0, 0.0])
    assert versus["difference"] == 25.0
    assert (versus["right_where_base_is_wrong"], versus["wrong_where_base_is_right"]) == (2, 1)
    assert versus["sign_test_p"] == 1.0


def test_a_job_waits_on_battery_and_on_a_nearly_empty_battery(monkeypatch):
    for mains, charge, enough in (
        (True, 80, True),
        (True, 14, False),
        (False, 80, False),
        (True, None, True),
    ):
        monkeypatch.setattr(machine, "on_ac_power", lambda mains=mains: mains)
        monkeypatch.setattr(machine, "battery_percent", lambda charge=charge: charge)
        assert machine.power_is_enough(15) is enough
    assert machine.wait_for_ac_power("test") == 0.0  # no battery, on mains power: no wait
