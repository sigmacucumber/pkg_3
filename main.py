import sys
import time
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QLabel, QMessageBox, QButtonGroup
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from ui_lab3 import Ui_MainWindow
from buffer_wrapper import BufferWrapper
from algorithms import ImageAlgorithms


class WorkerThread(QThread):
    progress = pyqtSignal(int)
    finished_ok = pyqtSignal(object, float)
    failed = pyqtSignal(str)

    def __init__(self, func, *args):
        super().__init__()
        self.func = func
        self.args = args

    def run(self):
        try:
            t0 = time.perf_counter()
            result = self.func(*self.args, progress_callback=self.progress.emit)
            elapsed = time.perf_counter() - t0
            self.finished_ok.emit(result, elapsed)
        except Exception as exc:
            self.failed.emit(str(exc))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)

        self.original_buffer = None
        self.current_buffer = None
        self.worker = None

        self.ui.labelOriginal.setScaledContents(False)
        self.ui.labelResult.setScaledContents(False)
        self.ui.labelOriginal.setMinimumSize(400, 300)
        self.ui.labelResult.setMinimumSize(400, 300)

        self.threshold_group = QButtonGroup(self)
        self.threshold_group.addButton(self.ui.radioOtsu)
        self.threshold_group.addButton(self.ui.radioIterative)
        self.threshold_group.addButton(self.ui.radioManual)
        self.threshold_group.addButton(self.ui.radioAdaptiveMean)
        self.threshold_group.addButton(self.ui.radioAdaptiveGauss)

        self.ui.btnLoadImage.clicked.connect(self.load_image)
        self.ui.btnSaveResult.clicked.connect(self.save_image)
        self.ui.btnApply.clicked.connect(self.process_image)
        self.ui.actionOpen.triggered.connect(self.load_image)
        self.ui.actionSave.triggered.connect(self.save_image)
        self.ui.actionExit.triggered.connect(self.close)

        self.ui.radioManual.toggled.connect(self.ui.spinManualThreshold.setEnabled)
        self.ui.radioLines.toggled.connect(self.ui.comboLineAngle.setEnabled)
        self.ui.radioEdges.toggled.connect(self.ui.comboEdgeOperator.setEnabled)
        self.ui.checkBinSegment.toggled.connect(self.on_bin_toggled)

        self.ui.radioOtsu.toggled.connect(self._on_global_toggled)
        self.ui.radioIterative.toggled.connect(self._on_global_toggled)
        self.ui.radioManual.toggled.connect(self._on_global_toggled)
        self.ui.radioAdaptiveMean.toggled.connect(self._on_adaptive_toggled)
        self.ui.radioAdaptiveGauss.toggled.connect(self._on_adaptive_toggled)

        self.set_status("Загрузите изображение для начала работы")

    def _on_global_toggled(self, checked: bool):
        if checked:
            self.ui.radioAdaptiveMean.setChecked(False)
            self.ui.radioAdaptiveGauss.setChecked(False)

    def _on_adaptive_toggled(self, checked: bool):
        if checked:
            self.ui.radioOtsu.setChecked(False)
            self.ui.radioIterative.setChecked(False)
            self.ui.radioManual.setChecked(False)

    def set_status(self, text: str):
        self.statusBar().showMessage(text)

    def on_bin_toggled(self, checked: bool):
        self.ui.spinSegThresh.setEnabled(checked)
        self.ui.labelSegThresh.setEnabled(checked)

    def load_image(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Открыть изображение", "",
            "Изображения (*.png *.jpg *.jpeg *.bmp *.tif)"
        )
        if not file_name:
            return
        img = QImage(file_name)
        if img.isNull():
            QMessageBox.warning(self, "Ошибка", "Не удалось загрузить изображение.")
            return
        img = img.convertToFormat(QImage.Format_RGB888)
        w, h = img.width(), img.height()
        bpl = img.bytesPerLine()
        ptr = img.bits()
        ptr.setsize(h * bpl)
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, bpl))[:, : w * 3].reshape((h, w, 3)).copy()
        self.original_buffer = BufferWrapper(arr)
        self.current_buffer = None
        self.refresh_views()
        self.set_status(f"Загружено: {w}x{h} px")

    def save_image(self):
        if self.current_buffer is None:
            QMessageBox.warning(self, "Внимание", "Сначала обработайте изображение.")
            return
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Сохранить результат", "result.png",
            "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp)"
        )
        if not file_name:
            return
        q_img = self.buffer_to_qimage(self.current_buffer)
        if not q_img.save(file_name):
            QMessageBox.warning(self, "Ошибка", "Не удалось сохранить изображение.")
        else:
            self.set_status(f"Сохранено: {file_name}")

    @staticmethod
    def buffer_to_qimage(buffer: BufferWrapper) -> QImage:
        u8 = np.ascontiguousarray(buffer.to_uint8())
        h, w = u8.shape[:2]
        if u8.ndim == 2:
            return QImage(u8.data, w, h, w, QImage.Format_Grayscale8).copy()
        return QImage(u8.data, w, h, w * 3, QImage.Format_RGB888).copy()

    def show_image(self, buffer: BufferWrapper, label: QLabel):
        q_img = self.buffer_to_qimage(buffer)
        available_size = label.size()
        if available_size.width() <= 1 or available_size.height() <= 1:
            return
        pixmap = QPixmap.fromImage(q_img).scaled(
            available_size.width() - 4,
            available_size.height() - 4,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        label.setPixmap(pixmap)
        label.setAlignment(Qt.AlignCenter)

    def refresh_views(self):
        if self.original_buffer is not None:
            self.show_image(self.original_buffer, self.ui.labelOriginal)
        if self.current_buffer is not None:
            self.show_image(self.current_buffer, self.ui.labelResult)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh_views()

    def set_controls_enabled(self, enabled: bool):
        self.ui.btnLoadImage.setEnabled(enabled)
        self.ui.btnSaveResult.setEnabled(enabled)
        self.ui.btnApply.setEnabled(enabled)
        self.ui.tabMethods.setEnabled(enabled)

    def process_image(self):
        if self.original_buffer is None:
            QMessageBox.warning(self, "Внимание", "Сначала загрузите изображение.")
            return
        if self.worker is not None and self.worker.isRunning():
            return

        tab_index = self.ui.tabMethods.currentIndex()
        if tab_index == 0:
            func, args = self.get_thresholding_func()
        else:
            func, args = self.get_segmentation_func()

        if func is None:
            return

        self.set_controls_enabled(False)
        self.set_status("Обработка...")

        self.worker = WorkerThread(func, *args)
        self.worker.progress.connect(lambda v: self.set_status(f"Обработка... {v}%"))
        self.worker.finished_ok.connect(self.on_processing_done)
        self.worker.failed.connect(self.on_processing_error)
        self.worker.start()

    def get_thresholding_func(self):
        if self.ui.radioOtsu.isChecked():
            return ImageAlgorithms.threshold_otsu, (self.original_buffer,)
        if self.ui.radioIterative.isChecked():
            return ImageAlgorithms.threshold_iterative, (self.original_buffer,)
        if self.ui.radioManual.isChecked():
            return ImageAlgorithms.threshold_manual, (self.original_buffer, self.ui.spinManualThreshold.value())
        if self.ui.radioAdaptiveMean.isChecked():
            return ImageAlgorithms.adaptive_threshold, (
                self.original_buffer,
                self.ui.spinBlockSize.value(),
                self.ui.spinConstantC.value(),
                "mean",
            )
        if self.ui.radioAdaptiveGauss.isChecked():
            return ImageAlgorithms.adaptive_threshold, (
                self.original_buffer,
                self.ui.spinBlockSize.value(),
                self.ui.spinConstantC.value(),
                "gaussian",
            )
        QMessageBox.warning(self, "Внимание", "Выберите метод пороговой обработки.")
        return None, None

    def get_segmentation_func(self):
        if self.ui.radioPoints.isChecked():
            return ImageAlgorithms.detect_points, (self.original_buffer,)
        if self.ui.radioLines.isChecked():
            return ImageAlgorithms.detect_lines, (self.original_buffer, self.ui.comboLineAngle.currentIndex())
        if self.ui.radioEdges.isChecked():
            operators = ["sobel", "prewitt", "roberts"]
            op = operators[self.ui.comboEdgeOperator.currentIndex()]
            return ImageAlgorithms.detect_edges, (self.original_buffer, op)
        QMessageBox.warning(self, "Внимание", "Выберите тип сегментации.")
        return None, None

    def on_processing_done(self, result_buffer: BufferWrapper, elapsed: float):
        self.current_buffer = result_buffer
        if self.ui.tabMethods.currentIndex() == 1 and self.ui.checkBinSegment.isChecked():
            threshold = float(self.ui.spinSegThresh.value())
            data = result_buffer.data
            binary = np.where(data >= threshold, 255.0, 0.0)
            self.current_buffer = BufferWrapper(binary)
        self.refresh_views()
        self.set_controls_enabled(True)
        self.set_status(f"Готово за {elapsed * 1000:.1f} мс")

    def on_processing_error(self, message: str):
        self.set_controls_enabled(True)
        self.set_status("Ошибка обработки")
        QMessageBox.critical(self, "Ошибка", message)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.resize(1100, 700)
    window.show()
    sys.exit(app.exec_())
