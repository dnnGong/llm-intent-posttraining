from intent_llm.prompts import build_sft_prompt, build_zero_shot_prompt


def test_zero_shot_prompt_contains_query():
    prompt = build_zero_shot_prompt("Is it available?")
    assert "Is it available?" in prompt
    assert "Label:" in prompt


def test_sft_prompt_contains_intent_marker():
    prompt = build_sft_prompt("Can you do 100?")
    assert prompt.endswith("Intent:")
