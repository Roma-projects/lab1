"""Гистограммы для задачи 4 второй части (статистики случайной матрицы)."""

import matplotlib.pyplot as plt

from grader_contracts.numpy_tasks import RandomMatrixInput
from numpy_tasks import matrix_statistics


def plot_histograms(matrix, bins: int = 10) -> None:
    rows, columns = matrix.shape

    # гистограммы значений по строкам
    fig, axes = plt.subplots(1, rows, figsize=(3 * rows, 3), squeeze=False)
    for i in range(rows):
        axes[0, i].hist(matrix[i, :], bins=bins, color="tab:blue", edgecolor="black")
        axes[0, i].set_title(f"Строка {i}")
    fig.suptitle("Гистограммы по строкам")
    fig.tight_layout()

    # гистограммы значений по столбцам
    fig, axes = plt.subplots(1, columns, figsize=(3 * columns, 3), squeeze=False)
    for j in range(columns):
        axes[0, j].hist(matrix[:, j], bins=bins, color="tab:orange", edgecolor="black")
        axes[0, j].set_title(f"Столбец {j}")
    fig.suptitle("Гистограммы по столбцам")
    fig.tight_layout()

    plt.show()


if __name__ == "__main__":
    stats = matrix_statistics(RandomMatrixInput(rows=4, columns=5, mean=0, std=1, seed=42))
    print("Средние по строкам:", stats.row_means)
    print("Средние по столбцам:", stats.column_means)
    print("Дисперсии по строкам:", stats.row_variances)
    print("Дисперсии по столбцам:", stats.column_variances)
    plot_histograms(stats.matrix)