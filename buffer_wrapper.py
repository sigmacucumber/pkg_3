import numpy as np


class BufferWrapper:

    def __init__(self, data):
        self.data = np.asarray(data, dtype=np.float64)
        if self.data.ndim == 2:
            self.height, self.width = self.data.shape
            self.channels = 1
        elif self.data.ndim == 3 and self.data.shape[2] == 3:
            self.height, self.width, self.channels = self.data.shape
        else:
            raise ValueError("Поддерживаются только grayscale и RGB изображения")

    def to_uint8(self):
        return np.clip(np.rint(self.data), 0, 255).astype(np.uint8)

    def to_grayscale(self):
        if self.channels == 1:
            return self.data.copy()
        return (0.299 * self.data[:, :, 0]
                + 0.587 * self.data[:, :, 1]
                + 0.114 * self.data[:, :, 2])
