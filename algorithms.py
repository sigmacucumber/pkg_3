import numpy as np
from buffer_wrapper import BufferWrapper


class ImageAlgorithms:
    """Основные алгоритмы варианта 9: пороговая обработка и сегментация."""

    @staticmethod
    def _report(callback, value):
        if callback is not None:
            callback(int(value))

    @staticmethod
    def _convolve2d(image, kernel):
        kh, kw = kernel.shape
        top, left = kh // 2, kw // 2
        bottom, right = kh - 1 - top, kw - 1 - left
        padded = np.pad(image, ((top, bottom), (left, right)), mode="reflect")
        h, w = image.shape
        windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
        return np.einsum("ijkl,kl->ij", windows, kernel)

    @staticmethod
    def threshold_otsu(buffer, progress_callback=None):
        ImageAlgorithms._report(progress_callback, 10)
        gray = np.clip(np.rint(buffer.to_grayscale()), 0, 255).astype(np.uint8)
        hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
        total = gray.size
        probability = hist / total
        omega = np.cumsum(probability)
        mean = np.cumsum(probability * np.arange(256))
        mean_total = mean[-1]
        denom = omega * (1.0 - omega)
        variance = np.zeros(256, dtype=np.float64)
        valid = denom > 0
        variance[valid] = (mean_total * omega[valid] - mean[valid]) ** 2 / denom[valid]
        threshold = int(np.argmax(variance))
        result = np.where(gray > threshold, 255.0, 0.0)
        ImageAlgorithms._report(progress_callback, 100)
        return BufferWrapper(result)

    @staticmethod
    def threshold_iterative(buffer, progress_callback=None):
        ImageAlgorithms._report(progress_callback, 10)
        gray = buffer.to_grayscale()
        threshold = float(np.mean(gray))
        for _ in range(100):
            foreground = gray > threshold
            background = ~foreground
            if not foreground.any() or not background.any():
                break
            new_threshold = (float(gray[foreground].mean()) + float(gray[background].mean())) / 2.0
            if abs(new_threshold - threshold) < 0.5:
                threshold = new_threshold
                break
            threshold = new_threshold
        result = np.where(gray > threshold, 255.0, 0.0)
        ImageAlgorithms._report(progress_callback, 100)
        return BufferWrapper(result)

    @staticmethod
    def adaptive_threshold(buffer, block_size, c, method="mean", progress_callback=None):
        ImageAlgorithms._report(progress_callback, 10)
        gray = buffer.to_grayscale()
        size = max(3, int(block_size))
        if size % 2 == 0:
            size += 1
        if method == "mean":
            kernel = np.ones((size, size), dtype=np.float64) / (size * size)
        elif method == "gaussian":
            sigma = max(0.8, 0.3 * ((size - 1) * 0.5 - 1) + 0.8)
            coords = np.arange(size, dtype=np.float64) - size // 2
            xx, yy = np.meshgrid(coords, coords)
            kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
            kernel /= kernel.sum()
        else:
            raise ValueError("Неизвестный метод адаптивной пороговой обработки")
        local_mean = ImageAlgorithms._convolve2d(gray, kernel)
        result = np.where(gray > (local_mean - float(c)), 255.0, 0.0)
        ImageAlgorithms._report(progress_callback, 100)
        return BufferWrapper(result)

    @staticmethod
    def detect_points(buffer, progress_callback=None):
        ImageAlgorithms._report(progress_callback, 20)
        gray = buffer.to_grayscale()
        kernel = np.array([[0.0, 1.0, 0.0],
                           [1.0, -4.0, 1.0],
                           [0.0, 1.0, 0.0]])
        result = np.abs(ImageAlgorithms._convolve2d(gray, kernel))
        ImageAlgorithms._report(progress_callback, 100)
        return BufferWrapper(result)

    @staticmethod
    def detect_lines(buffer, angle, progress_callback=None):
        ImageAlgorithms._report(progress_callback, 20)
        gray = buffer.to_grayscale()
        kernels = {
            0: np.array([[-1., -1., -1.], [2., 2., 2.], [-1., -1., -1.]]),
            1: np.array([[-1., -1., 2.], [-1., 2., -1.], [2., -1., -1.]]),
            2: np.array([[-1., 2., -1.], [-1., 2., -1.], [-1., 2., -1.]]),
            3: np.array([[2., -1., -1.], [-1., 2., -1.], [-1., -1., 2.]]),
        }
        result = np.abs(ImageAlgorithms._convolve2d(gray, kernels.get(int(angle), kernels[0])))
        ImageAlgorithms._report(progress_callback, 100)
        return BufferWrapper(result)

    @staticmethod
    def detect_edges(buffer, operator="sobel", progress_callback=None):
        ImageAlgorithms._report(progress_callback, 20)
        gray = buffer.to_grayscale()
        if operator == "sobel":
            kx = np.array([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
            ky = np.array([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]])
        elif operator == "prewitt":
            kx = np.array([[-1., 0., 1.], [-1., 0., 1.], [-1., 0., 1.]])
            ky = np.array([[-1., -1., -1.], [0., 0., 0.], [1., 1., 1.]])
        elif operator == "roberts":
            kx = np.array([[1., 0.], [0., -1.]])
            ky = np.array([[0., 1.], [-1., 0.]])
        else:
            raise ValueError("Неизвестный оператор обнаружения перепадов яркости")
        gx = ImageAlgorithms._convolve2d(gray, kx)
        gy = ImageAlgorithms._convolve2d(gray, ky)
        magnitude = np.sqrt(gx * gx + gy * gy)
        ImageAlgorithms._report(progress_callback, 100)
        return BufferWrapper(magnitude)
