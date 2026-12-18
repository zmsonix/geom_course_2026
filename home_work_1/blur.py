import numpy as np


def pad_image(image: np.ndarray, pad: int, mode: str) -> np.ndarray:
    if pad < 0:
        raise ValueError("pad должен быть неотрицательным")

    if mode not in ("zero", "edge"):
        raise ValueError("Режим должен быть 'zero' или 'edge'")

    if pad == 0:
        return image.copy()

    N, M = image.shape
    padded = np.zeros((N + 2 * pad, M + 2 * pad), dtype=image.dtype)

    if mode == "zero":
        padded[pad:pad + N, pad:pad + M] = image
        return padded

    padded[pad:pad + N, pad:pad + M] = image
    padded[:pad, pad:pad + M] = image[0, :]
    padded[pad + N:, pad:pad + M] = image[-1, :]
    padded[pad:pad + N, :pad] = image[:, 0][:, None]
    padded[pad:pad + N, pad + M:] = image[:, -1][:, None]
    padded[:pad, :pad] = image[0, 0]
    padded[:pad, pad + M:] = image[0, -1]
    padded[pad + N:, :pad] = image[-1, 0]
    padded[pad + N:, pad + M:] = image[-1, -1]
    return padded


def box_blur(image: np.ndarray, kernel_size: int, mode: str) -> np.ndarray:
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size должен быть положительным нечётным числом")

    pad = kernel_size // 2
    padded = pad_image(image, pad, mode)
    N, M = image.shape
    blurred = np.zeros((N, M), dtype=np.float64)

    for i in range(N):
        for j in range(M):
            window = padded[i:i + kernel_size, j:j + kernel_size]
            blurred[i, j] = np.mean(window)

    if image.dtype in (np.uint8, np.int16, np.int32, np.int64):
        blurred = np.round(blurred)

    return blurred.astype(image.dtype)