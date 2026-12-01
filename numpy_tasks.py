"""Заготовки задач на NumPy."""

import numpy as np
from grader_contracts.numpy_tasks import (
    BinarizeInput, ChessInput, EllipseInput, MatrixInput, MatrixStatistics,
    MatrixVectorBatchInput, OneHotInput, RandomMatrixInput, RectangleInput,
    TimeSeriesInput, TimeSeriesStatistics,
)


def sum_prod(data: MatrixVectorBatchInput) -> np.ndarray:
    matrices, vectors = data.matrices, data.vectors
    matrices = np.asarray(matrices)
    vectors = np.asarray(vectors)
    if len(matrices) != len(vectors):
        raise ValueError("Количество матриц и векторов должно совпадать")
    products = matrices @ vectors
    return np.sum(products, axis=0)


def binarize(data: BinarizeInput) -> np.ndarray:
    matrix, threshold = data.matrix, data.threshold
    matrix = np.asarray(matrix)
    return (matrix > threshold).astype(int)


def unique_rows(data: MatrixInput) -> list[list[float]]:
    matrix = data.matrix
    matrix = np.asarray(matrix)
    result = []
    for row in matrix:
        result.append(np.unique(row).tolist())
    return result


def unique_columns(data: MatrixInput) -> list[list[float]]:
    matrix = data.matrix
    matrix = np.asarray(matrix)
    result = []
    for col in matrix.T:
        result.append(np.unique(col).tolist())
    return result


def matrix_statistics(data: RandomMatrixInput) -> MatrixStatistics:
    rows, columns, mean, std, seed = data.rows, data.columns, data.mean, data.std, data.seed
    rng = np.random.default_rng(seed)
    matrix = rng.normal(loc=mean, scale=std, size=(rows, columns))

    return MatrixStatistics(
        matrix=matrix,
        row_means=matrix.mean(axis=1), 
        column_means=matrix.mean(axis=0),
        row_variances=matrix.var(axis=1),
        column_variances=matrix.var(axis=0),
    )


def chess(data: ChessInput) -> np.ndarray:
    rows, columns, first, second = data.rows, data.columns, data.first, data.second
    i, j = np.indices((rows, columns))
    return np.where((i + j) % 2 == 0, first, second)


def draw_rectangle(data: RectangleInput) -> np.ndarray:
    width, height = data.width, data.height
    image_height, image_width = data.image_height, data.image_width
    shape_color, background_color = data.shape_color, data.background_color

    image = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    image[:, :] = background_color
    top = max((image_height - height) // 2, 0)
    left = max((image_width - width) // 2, 0)
    image[top:top + height, left:left + width] = shape_color
    return image


def draw_ellipse(data: EllipseInput) -> np.ndarray:
    semi_axis_x, semi_axis_y = data.semi_axis_x, data.semi_axis_y
    image_height, image_width = data.image_height, data.image_width
    shape_color, background_color = data.shape_color, data.background_color
    if semi_axis_x <= 0 or semi_axis_y <= 0:
        raise ValueError("Полуоси эллипса должны быть положительными")
    image = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    image[:, :] = background_color
    x0 = (image_width - 1) / 2
    y0 = (image_height - 1) / 2
    y, x = np.indices((image_height, image_width))
    mask = (x - x0) ** 2 / semi_axis_x ** 2 + (y - y0) ** 2 / semi_axis_y ** 2 <= 1
    image[mask] = shape_color
    return image


def analyze_time_series(data: TimeSeriesInput) -> TimeSeriesStatistics:
    values, window = data.values, data.window
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        raise ValueError("Ряд не должен быть пустым")
    if window < 1 or window > len(values):
        raise ValueError("Размер окна должен быть от 1 до длины ряда")
    middle = values[1:-1]
    left = values[:-2]
    right = values[2:]
    maxima = np.where((middle > left) & (middle > right))[0] + 1
    minima = np.where((middle < left) & (middle < right))[0] + 1
    moving_average = np.convolve(values, np.ones(window) / window, mode="valid")
    return TimeSeriesStatistics(
        mean=float(values.mean()),
        variance=float(values.var()),
        std=float(values.std()),
        local_maxima_indices=maxima,
        local_minima_indices=minima,
        moving_average=moving_average,
    )


def one_hot(data: OneHotInput) -> np.ndarray:
    labels, class_count = data.labels, data.class_count
    labels = np.asarray(labels, dtype=int)
    if np.any(labels < 0):
        raise ValueError("Метки должны быть неотрицательными")
    if class_count is None:
        class_count = int(labels.max()) + 1 if len(labels) > 0 else 0
    elif len(labels) > 0 and labels.max() >= class_count:
        raise ValueError("Метка не помещается в заданное количество классов")
    result = np.zeros((len(labels), class_count), dtype=int)
    result[np.arange(len(labels)), labels] = 1
    return result
