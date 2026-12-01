import numpy as np
import pytest

from grader_contracts.numpy_tasks import (
    BinarizeInput, ChessInput, EllipseInput, MatrixInput, MatrixVectorBatchInput,
    OneHotInput, RandomMatrixInput, RectangleInput, TimeSeriesInput,
)
from numpy_tasks import (
    analyze_time_series, binarize, chess, draw_ellipse, draw_rectangle,
    matrix_statistics, one_hot, sum_prod, unique_columns, unique_rows,
)


# ---------- Задача 1 ----------
def test_sum_prod_matches_loop():
    rng = np.random.default_rng(0)
    matrices = rng.normal(size=(4, 3, 3))
    vectors = rng.normal(size=(4, 3, 1))

    expected = np.zeros((3, 1))
    for a, x in zip(matrices, vectors):
        expected += a @ x

    result = sum_prod(MatrixVectorBatchInput(matrices, vectors))
    assert result.shape == (3, 1)
    assert np.allclose(result, expected)


def test_sum_prod_identity():
    matrices = [np.eye(2), 2 * np.eye(2)]
    vectors = [np.array([[1], [2]]), np.array([[3], [4]])]
    result = sum_prod(MatrixVectorBatchInput(matrices, vectors))
    assert np.array_equal(result, np.array([[7], [10]]))


def test_sum_prod_single_and_size_one():
    result = sum_prod(MatrixVectorBatchInput([[[5]]], [[[2]]]))
    assert np.array_equal(result, np.array([[10]]))


def test_sum_prod_wrong_count():
    with pytest.raises(ValueError):
        sum_prod(MatrixVectorBatchInput([np.eye(2)], [np.ones((2, 1))] * 2))


# ---------- Задача 2 ----------
def test_binarize_basic():
    matrix = np.array([[0.1, 0.5], [0.6, 1.0]])
    result = binarize(BinarizeInput(matrix, 0.5))
    assert np.array_equal(result, np.array([[0, 0], [1, 1]]))  # 0.5 не строго больше


def test_binarize_does_not_change_input():
    matrix = np.array([[1, 2], [3, 4]])
    copy = matrix.copy()
    binarize(BinarizeInput(matrix, 2))
    assert np.array_equal(matrix, copy)


def test_binarize_default_threshold_and_extremes():
    assert np.array_equal(binarize(BinarizeInput([[0.4, 0.7]])), [[0, 1]])
    assert np.array_equal(binarize(BinarizeInput([[1, 2]], 100)), [[0, 0]])
    assert np.array_equal(binarize(BinarizeInput([[1, 2]], -100)), [[1, 1]])


# ---------- Задача 3 ----------
def test_unique_rows_and_columns():
    matrix = np.array([[1, 2, 2],
                       [3, 3, 3],
                       [1, 2, 1]])
    assert unique_rows(MatrixInput(matrix)) == [[1, 2], [3], [1, 2]]
    assert unique_columns(MatrixInput(matrix)) == [[1, 3], [2, 3], [1, 2, 3]]


def test_unique_single_row_and_column():
    assert unique_rows(MatrixInput([[5, 1, 5]])) == [[1, 5]]
    assert unique_columns(MatrixInput([[5, 1, 5]])) == [[5], [1], [5]]
    assert unique_rows(MatrixInput([[4], [4]])) == [[4], [4]]
    assert unique_columns(MatrixInput([[4], [4]])) == [[4]]


# ---------- Задача 4 ----------
def test_matrix_statistics_shapes_and_values():
    stats = matrix_statistics(RandomMatrixInput(rows=3, columns=4, mean=5, std=2, seed=1))
    m = stats.matrix
    assert m.shape == (3, 4)
    assert np.allclose(stats.row_means, m.mean(axis=1))
    assert np.allclose(stats.column_means, m.mean(axis=0))
    assert np.allclose(stats.row_variances, m.var(axis=1))
    assert np.allclose(stats.column_variances, m.var(axis=0))


def test_matrix_statistics_seed_is_reproducible():
    a = matrix_statistics(RandomMatrixInput(5, 5, seed=7)).matrix
    b = matrix_statistics(RandomMatrixInput(5, 5, seed=7)).matrix
    c = matrix_statistics(RandomMatrixInput(5, 5, seed=8)).matrix
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_matrix_statistics_distribution():
    stats = matrix_statistics(RandomMatrixInput(500, 500, mean=3, std=2, seed=0))
    assert stats.matrix.mean() == pytest.approx(3, abs=0.05)
    assert stats.matrix.std() == pytest.approx(2, abs=0.05)


# ---------- Задача 5 ----------
def test_chess_example():
    expected = np.array([[0, 1, 0, 1],
                         [1, 0, 1, 0],
                         [0, 1, 0, 1]])
    assert np.array_equal(chess(ChessInput(3, 4, 0, 1)), expected)


def test_chess_edge_cases():
    assert np.array_equal(chess(ChessInput(1, 1, 7, 9)), [[7]])
    assert np.array_equal(chess(ChessInput(1, 3, 7, 9)), [[7, 9, 7]])
    assert np.array_equal(chess(ChessInput(3, 1, 7, 9)), [[7], [9], [7]])


def test_chess_neighbours_differ():
    board = chess(ChessInput(5, 6, 2.5, -1))
    assert np.all(board[:, 1:] != board[:, :-1])
    assert np.all(board[1:, :] != board[:-1, :])


# ---------- Задача 6 ----------
RED, WHITE = (255, 0, 0), (255, 255, 255)


def test_draw_rectangle():
    image = draw_rectangle(RectangleInput(width=4, height=2, image_height=6, image_width=8,
                                          shape_color=RED, background_color=WHITE))
    assert image.shape == (6, 8, 3)
    mask = np.all(image == RED, axis=2)
    expected = np.zeros((6, 8), dtype=bool)
    expected[2:4, 2:6] = True
    assert np.array_equal(mask, expected)
    assert np.all(image[~mask] == WHITE)


def test_draw_rectangle_full_image():
    image = draw_rectangle(RectangleInput(5, 5, 5, 5, RED, WHITE))
    assert np.all(image == RED)


def test_draw_ellipse():
    image = draw_ellipse(EllipseInput(semi_axis_x=3, semi_axis_y=2, image_height=11,
                                      image_width=11, shape_color=RED, background_color=WHITE))
    assert image.shape == (11, 11, 3)
    mask = np.all(image == RED, axis=2)
    assert mask[5, 5]                            # центр закрашен
    assert mask[5, 2] and mask[5, 8]             # концы горизонтальной полуоси
    assert mask[3, 5] and mask[7, 5]             # концы вертикальной полуоси
    assert not mask[5, 1] and not mask[2, 5]     # чуть дальше — уже фон
    assert not mask[0, 0]
    assert np.array_equal(mask, mask[::-1, ::-1])  # эллипс симметричен


def test_draw_ellipse_bad_axis():
    with pytest.raises(ValueError):
        draw_ellipse(EllipseInput(0, 2, 5, 5, RED, WHITE))


# ---------- Задача 7 ----------
def test_time_series():
    values = [1, 3, 2, 5, 4, 4, 6, 1]
    stats = analyze_time_series(TimeSeriesInput(values, 3))
    assert stats.mean == pytest.approx(np.mean(values))
    assert stats.variance == pytest.approx(np.var(values))
    assert stats.std == pytest.approx(np.std(values))
    assert list(stats.local_maxima_indices) == [1, 3, 6]
    assert list(stats.local_minima_indices) == [2]       # плато 4, 4 не экстремум
    assert np.allclose(stats.moving_average, [2, 10 / 3, 11 / 3, 13 / 3, 14 / 3, 11 / 3])
    assert len(stats.moving_average) == len(values) - 3 + 1


def test_time_series_edge_windows():
    values = [2, 4, 6]
    assert np.allclose(analyze_time_series(TimeSeriesInput(values, 1)).moving_average, values)
    assert np.allclose(analyze_time_series(TimeSeriesInput(values, 3)).moving_average, [4])


def test_time_series_short_and_monotonic():
    stats = analyze_time_series(TimeSeriesInput([5], 1))
    assert len(stats.local_maxima_indices) == 0
    assert len(stats.local_minima_indices) == 0
    stats = analyze_time_series(TimeSeriesInput([1, 2, 3, 4], 2))
    assert len(stats.local_maxima_indices) == 0


def test_time_series_bad_window():
    with pytest.raises(ValueError):
        analyze_time_series(TimeSeriesInput([1, 2], 3))
    with pytest.raises(ValueError):
        analyze_time_series(TimeSeriesInput([1, 2], 0))


# ---------- Задача 8 ----------
def test_one_hot_example():
    expected = np.array([[1, 0, 0, 0],
                         [0, 0, 1, 0],
                         [0, 0, 0, 1],
                         [1, 0, 0, 0]])
    assert np.array_equal(one_hot(OneHotInput([0, 2, 3, 0])), expected)


def test_one_hot_explicit_class_count():
    result = one_hot(OneHotInput([1, 0], class_count=5))
    assert result.shape == (2, 5)
    assert np.array_equal(result, [[0, 1, 0, 0, 0], [1, 0, 0, 0, 0]])


def test_one_hot_edge_cases():
    assert np.array_equal(one_hot(OneHotInput([0])), [[1]])
    assert one_hot(OneHotInput([])).shape == (0, 0)
    with pytest.raises(ValueError):
        one_hot(OneHotInput([3], class_count=2))
    with pytest.raises(ValueError):
        one_hot(OneHotInput([-1]))