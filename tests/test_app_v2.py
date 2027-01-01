from app_v2 import contains_chinese


def test_contains_chinese_accepts_simplified_and_traditional_characters():
    assert contains_chinese("我喜欢中文")
    assert contains_chinese("我喜歡中文")


def test_contains_chinese_rejects_non_chinese_input():
    assert not contains_chinese("Hello, world!")
    assert not contains_chinese("12345")


def test_contains_chinese_handles_mixed_input():
    assert contains_chinese("I am learning 中文")
