"""Заготовки задач на базовый Python."""

from grader_contracts.python_basics import PositiveIntegerInput, TextInput, VectorPairInput


def count_vowels(data: TextInput) -> int:
    text = data.value
    vowels = set("aeiouAEIOU")
    return sum(1 for ch in text if ch in vowels)


def has_unique_characters(data: TextInput) -> bool:
    text = data.value
    return len(text) == len(set(text))


def count_one_bits(data: PositiveIntegerInput) -> int:
    number = data.value
    return bin(number).count("1")


def multiplicative_persistence(data: PositiveIntegerInput) -> int:
    number = data.value
    steps = 0
    while number >= 10:
        product = 1
        for digit in str(number):
            product *= int(digit)
        number = product
        steps += 1
    return steps


def mse(data: VectorPairInput) -> float:
    predicted, expected = data.predicted, data.expected
    n = len(predicted)
    if n != len(expected):
        raise ValueError("Векторы должны быть одинаковой длины")
    if n == 0:
        raise ValueError("Векторы не должны быть пустыми")
    if n == 0:
        return 0.0
    total = sum((p - e) ** 2 for p, e in zip(predicted, expected))
    return total / n


def prime_factorization(data: PositiveIntegerInput) -> str:
    number = data.value
    n = data.value
    result = []
    divisor = 2
    while divisor * divisor <= n:
        if n % divisor == 0:
            power = 0
            while n % divisor == 0:
                n //= divisor
                power += 1
            result.append(f"({divisor}**{power})" if power > 1 else f"({divisor})")
        divisor += 1
    if n > 1:
        result.append(f"({n})")
    return "".join(result)


def pyramid(data: PositiveIntegerInput) -> int | str:
    cube_count = data.value
    total, k = 0, 0
    while total < cube_count:
        k += 1
        total += k * k
    return k if total == cube_count else "It is impossible"


def is_balanced_number(data: PositiveIntegerInput) -> bool:
    number = data.value
    digits = list(map(int, str(number)))
    n = len(digits)
    mid = n // 2
    if n % 2 == 1:
        left, right = digits[:mid], digits[mid + 1:]
    else:
        left, right = digits[:mid - 1], digits[mid + 1:]
    return sum(left) == sum(right)
