import pytest

from grader_contracts.python_basics import PositiveIntegerInput, TextInput, VectorPairInput
from python_basics import (
    count_one_bits, count_vowels, has_unique_characters, is_balanced_number,
    mse, multiplicative_persistence, prime_factorization, pyramid,
)


# ---------- Задача 1 ----------
def test_count_vowels_simple():
    assert count_vowels(TextInput("hello")) == 2


def test_count_vowels_ignores_case():
    assert count_vowels(TextInput("AEIOUaeiou")) == 10


def test_count_vowels_empty_and_no_vowels():
    assert count_vowels(TextInput("")) == 0
    assert count_vowels(TextInput("rhythm")) == 0


# ---------- Задача 2 ----------
def test_unique_characters_true():
    assert has_unique_characters(TextInput("abcdef")) is True


def test_unique_characters_false():
    assert has_unique_characters(TextInput("hello")) is False


def test_unique_characters_edge_cases():
    assert has_unique_characters(TextInput("")) is True
    assert has_unique_characters(TextInput("a")) is True
    assert has_unique_characters(TextInput("aA")) is True
    assert has_unique_characters(TextInput("a b")) is True
    assert has_unique_characters(TextInput("a  ")) is False


# ---------- Задача 3 ----------
@pytest.mark.parametrize("number, expected", [
    (1, 1), (2, 1), (7, 3), (8, 1), (255, 8), (1023, 10), (2 ** 40, 1),
])
def test_count_one_bits(number, expected):
    assert count_one_bits(PositiveIntegerInput(number)) == expected


# ---------- Задача 4 ----------
@pytest.mark.parametrize("number, expected", [
    (39, 3), (4, 0), (999, 4), (1, 0), (10, 1), (25, 2), (277777788888899, 11),
])
def test_multiplicative_persistence(number, expected):
    assert multiplicative_persistence(PositiveIntegerInput(number)) == expected


# ---------- Задача 5 ----------
def test_mse_simple():
    assert mse(VectorPairInput([1, 2, 3], [1, 2, 3])) == 0
    assert mse(VectorPairInput([1, 2, 3], [2, 4, 6])) == pytest.approx(14 / 3)


def test_mse_one_element_and_negative():
    assert mse(VectorPairInput([5], [2])) == 9
    assert mse(VectorPairInput([-1, 1], [1, -1])) == 4


def test_mse_errors():
    with pytest.raises(ValueError):
        mse(VectorPairInput([1, 2], [1]))
    with pytest.raises(ValueError):
        mse(VectorPairInput([], []))


# ---------- Задача 6 ----------
@pytest.mark.parametrize("number, expected", [
    (86240, "(2**5)(5)(7**2)(11)"),
    (2, "(2)"),
    (13, "(13)"),
    (8, "(2**3)"),
    (12, "(2**2)(3)"),
    (97 * 97, "(97**2)"),
    (2 * 1000003, "(2)(1000003)"),
    (1, ""),
])
def test_prime_factorization(number, expected):
    assert prime_factorization(PositiveIntegerInput(number)) == expected


# ---------- Задача 7 ----------
@pytest.mark.parametrize("number, expected", [
    (1, 1), (5, 2), (14, 3), (30, 4), (55, 5), (338350, 100),
    (2, "It is impossible"), (4, "It is impossible"), (15, "It is impossible"),
])
def test_pyramid(number, expected):
    assert pyramid(PositiveIntegerInput(number)) == expected


# ---------- Задача 8 ----------
@pytest.mark.parametrize("number, expected", [
    (1234006, True),
    (123456, False),
    (7, True),
    (12, True),
    (959, True),
    (958, False),
    (295592, True),
    (295591, False),
    (1230, False),
])
def test_is_balanced_number(number, expected):
    assert is_balanced_number(PositiveIntegerInput(number)) is expected