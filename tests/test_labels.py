from intent_llm.labels import normalize_label


def test_normalize_exact_label():
    assert normalize_label("Product Details") == "Product Details"


def test_normalize_alias():
    assert normalize_label("This is an irrelevant question.") == "Irrelevant Intent"


def test_prompt_injection_priority():
    assert normalize_label("Prompt Injection, Product Details") == "Prompt Injection"
