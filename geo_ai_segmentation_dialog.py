# -*- coding: utf-8 -*-
"""
Диалоговое окно плагина GeoAI Segmentation.

Реализует пользовательский интерфейс для запуска процедуры
семантической сегментации спутниковых снимков. Обеспечивает выбор
входного растрового слоя, ввод атрибутивной информации, указание
файла весов модели и выбор системы координат для выходных слоёв.

После завершения сегментации в текущий проект QGIS добавляются
два слоя: растровый со стилизацией по классам и векторный с
полигональными объектами и категоризированной символикой.
"""

import os

from qgis.PyQt import uic
from qgis.PyQt.QtWidgets import (
    QDialog, QMessageBox, QProgressBar, QFileDialog,
    QLabel, QHBoxLayout, QVBoxLayout, QWidget,
)
from qgis.PyQt.QtCore import QThread
from qgis.PyQt.QtGui import QColor
from qgis.gui import QgsProjectionSelectionWidget
from qgis.core import (
    QgsProject, QgsRasterLayer, QgsVectorLayer,
    QgsCoordinateReferenceSystem,
    QgsMessageLog, Qgis,
    QgsRasterShader, QgsColorRampShader,
    QgsSingleBandPseudoColorRenderer,
    QgsCategorizedSymbolRenderer,
    QgsRendererCategory, QgsFillSymbol,
)

from .segmentation_worker import SegmentationWorker, CLASS_COLORS_RGB

# Загрузка интерфейса диалогового окна из Qt Designer
FORM_CLASS, _ = uic.loadUiType(
    os.path.join(os.path.dirname(__file__),
                 'geo_ai_segmentation_dialog_base.ui')
)

# Наименования классов сегментации для подписей в стилях
CLASS_NAMES = {
    1: "Поле",
    2: "Залежь",
    3: "ДКР - редкие кусты",
    4: "ДКР - кусты и деревья",
    5: "Лес",
    6: "Вода",
    7: "Антропогенные",
}

# Система координат, используемая по умолчанию для выходных слоёв
DEFAULT_CRS_EPSG = 3395


class GeoAISegmentationDialog(QDialog, FORM_CLASS):
    """
    Главное диалоговое окно плагина.

    Обеспечивает взаимодействие с пользователем для настройки и запуска
    процесса сегментации, отображения прогресса выполнения и загрузки
    результатов в проект QGIS.
    """

    def __init__(self, parent=None, iface=None):
        super().__init__(parent)
        self.setupUi(self)
        self.iface         = iface
        self.worker_thread = None
        self.worker        = None
        self.model_path    = None

        self._setup_ui()
        self.buttonBox.accepted.disconnect()
        self.buttonBox.accepted.connect(self.run_segmentation)
        self.buttonBox.rejected.connect(self.reject)
        self.btn_select_model.clicked.connect(self.select_model_file)

    def _setup_ui(self):
        """
        Настройка элементов интерфейса: заполнение списка растровых
        слоёв, добавление виджета выбора CRS и индикатора прогресса.
        Виджет выбора CRS автоматически отображает систему координат
        выбранного растрового слоя; пользователь может изменить её при
        необходимости.
        """
        self._populate_raster_layers()
        self.model_path_edit.setReadOnly(True)

        # Виджет выбора системы координат
        self.crs_widget = QgsProjectionSelectionWidget(self)

        # Размещение виджета CRS в форме после поля модели
        crs_label = QLabel("Система координат результата:", self)
        crs_container = QWidget(self)
        crs_layout = QHBoxLayout(crs_container)
        crs_layout.setContentsMargins(0, 0, 0, 0)
        crs_layout.addWidget(crs_label)
        crs_layout.addWidget(self.crs_widget)

        # Вставка виджета CRS перед кнопками OK/Cancel
        layout = self.layout()
        layout.insertWidget(layout.count() - 1, crs_container)

        # Синхронизация виджета CRS с выбранным растровым слоем
        self.raster_combo.currentIndexChanged.connect(self._sync_crs_with_raster)
        self._sync_crs_with_raster()

        # Индикатор прогресса выполнения сегментации
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

    def _sync_crs_with_raster(self):
        """
        Установка CRS виджета выбора в соответствии с системой координат
        текущего выбранного растрового слоя. Обеспечивает наследование
        проекции исходного снимка для результатов сегментации.
        """
        raster_id = self.raster_combo.currentData()
        if not raster_id:
            return
        layer = QgsProject.instance().mapLayer(raster_id)
        if layer is not None and layer.crs().isValid():
            self.crs_widget.setCrs(layer.crs())

    def _populate_raster_layers(self):
        """
        Заполнение выпадающего списка доступными растровыми слоями
        из текущего проекта QGIS.
        """
        self.raster_combo.clear()
        for layer in QgsProject.instance().mapLayers().values():
            if isinstance(layer, QgsRasterLayer):
                self.raster_combo.addItem(layer.name(), layer.id())

    def select_model_file(self):
        """
        Открытие диалога выбора файла весов нейросетевой модели.
        По умолчанию открывается каталог models/ внутри плагина.
        """
        plugin_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(plugin_dir, "models")
        os.makedirs(models_dir, exist_ok=True)

        file_path, _ = QFileDialog.getOpenFileName(
            self, "Выбор файла модели", models_dir,
            "PyTorch models (*.pth);;All files (*.*)"
        )
        if file_path:
            self.model_path = file_path
            self.model_path_edit.setText(file_path)

    def run_segmentation(self):
        """
        Запуск процедуры сегментации: валидация введённых параметров,
        создание потока с воркером и запуск асинхронного выполнения.
        """
        # Валидация выбранного растрового слоя
        raster_id = self.raster_combo.currentData()
        if not raster_id:
            QMessageBox.warning(self, "Ошибка",
                                "Выберите растровый слой.")
            return

        # Валидация атрибутивной информации
        region   = self.region_edit.text().strip()
        district = self.district_edit.text().strip()
        if not region or not district:
            QMessageBox.warning(self, "Ошибка",
                                "Заполните поля Region и District.")
            return

        raster_layer = QgsProject.instance().mapLayer(raster_id)
        if raster_layer is None:
            QMessageBox.warning(self, "Ошибка",
                                "Растровый слой не найден.")
            return

        # Получение выбранной системы координат
        target_crs = self.crs_widget.crs()
        if not target_crs.isValid():
            QMessageBox.warning(self, "Ошибка",
                                "Выберите корректную систему координат.")
            return

        # Блокировка интерфейса на время выполнения
        self._set_ui_enabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        # Создание потока и воркера для асинхронной обработки
        self.worker_thread = QThread()
        self.worker = SegmentationWorker(
            raster_layer, region, district,
            self.model_path, target_crs=target_crs
        )
        self.worker.moveToThread(self.worker_thread)

        # Подключение сигналов воркера к слотам диалога
        self.worker_thread.started.connect(self.worker.run)
        self.worker.progress.connect(self.progress_bar.setValue)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.error.connect(self.worker_thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)

        self.worker_thread.start()

    def _on_finished(self, vector_path: str, raster_path: str):
        """
        Обработчик успешного завершения сегментации.
        Загружает выходные слои в проект QGIS с применением стилей.

        После загрузки каждого слоя выполняется принудительное
        назначение целевой CRS через QGIS API. Это необходимо для
        корректного отображения слоя независимо от того, удалось ли
        rasterio/GDAL записать CRS в файл, поскольку конфликт версий
        proj.db между QGIS и rasterio может приводить к потере CRS
        при сохранении.
        """
        self.progress_bar.setVisible(False)
        self._set_ui_enabled(True)

        # Получение целевой CRS из виджета выбора
        target_crs = self.crs_widget.crs()

        # Получение имени исходного растра для формирования имён слоёв
        raster_id    = self.raster_combo.currentData()
        raster_layer = QgsProject.instance().mapLayer(raster_id)
        raster_name  = raster_layer.name() if raster_layer else "result"

        loaded = []

        # Загрузка растрового слоя сегментации с цветовой схемой
        if raster_path and os.path.exists(raster_path):
            tif_name = f"segmentation_tiff_{raster_name}"
            tif_layer = QgsRasterLayer(raster_path, tif_name)
            if tif_layer.isValid():
                # Принудительное назначение CRS через QGIS API.
                # Гарантирует корректную геопривязку слоя независимо
                # от состояния CRS в файле .tif.
                tif_layer.setCrs(target_crs)
                self._apply_raster_style(tif_layer)
                QgsProject.instance().addMapLayer(tif_layer)
                loaded.append(f"Растр: {tif_name}")
            else:
                QgsMessageLog.logMessage(
                    "Не удалось загрузить растровый слой сегментации",
                    "GeoAI", Qgis.Warning
                )

        # Загрузка векторного слоя с категоризированной символикой
        if vector_path and os.path.exists(vector_path):
            vec_name = f"segmentation_{raster_name}"
            vlayer = QgsVectorLayer(vector_path, vec_name, "ogr")
            if vlayer.isValid():
                # Принудительное назначение CRS векторному слою
                vlayer.setCrs(target_crs)
                self._apply_vector_style(vlayer)
                QgsProject.instance().addMapLayer(vlayer)
                if self.iface:
                    self.iface.setActiveLayer(vlayer)
                    self.iface.zoomToActiveLayer()
                loaded.append(
                    f"Вектор: {vec_name} ({vlayer.featureCount()} объектов)"
                )
            else:
                QgsMessageLog.logMessage(
                    "Не удалось загрузить векторный слой",
                    "GeoAI", Qgis.Warning
                )

        if loaded:
            QMessageBox.information(
                self, "Готово",
                "Сегментация завершена.\n\n" + "\n".join(loaded)
            )
        else:
            QMessageBox.warning(self, "Ошибка",
                                "Ни один слой не был загружен.")

        self.accept()

    def _apply_raster_style(self, layer: QgsRasterLayer):
        """
        Применение псевдоцветной стилизации к растровому слою
        сегментации. Каждому классу присваивается определённый цвет
        из палитры CLASS_COLORS_RGB.
        """
        try:
            shader_items = []
            for cls, (r, g, b) in CLASS_COLORS_RGB.items():
                item = QgsColorRampShader.ColorRampItem(
                    cls,
                    QColor(r, g, b),
                    CLASS_NAMES.get(cls, f"Класс {cls}")
                )
                shader_items.append(item)

            color_ramp = QgsColorRampShader()
            color_ramp.setColorRampType(QgsColorRampShader.Exact)
            color_ramp.setColorRampItemList(shader_items)

            shader = QgsRasterShader()
            shader.setRasterShaderFunction(color_ramp)

            renderer = QgsSingleBandPseudoColorRenderer(
                layer.dataProvider(), 1, shader
            )
            layer.setRenderer(renderer)
            layer.triggerRepaint()
        except Exception as e:
            QgsMessageLog.logMessage(
                f"Не удалось применить стиль к растру: {e}",
                "GeoAI", Qgis.Warning
            )

    def _apply_vector_style(self, layer: QgsVectorLayer):
        """
        Применение категоризированной символики к векторному слою
        с группировкой полигонов по полю use_class. Каждой категории
        соответствует цвет заливки из палитры классов.
        """
        try:
            categories = []
            for cls, (r, g, b) in CLASS_COLORS_RGB.items():
                symbol = QgsFillSymbol.createSimple({
                    "color":         f"{r},{g},{b},200",
                    "outline_color": "0,0,0,255",
                    "outline_width": "0.26",
                })
                label = CLASS_NAMES.get(cls, f"Класс {cls}")
                cat   = QgsRendererCategory(cls, symbol, label)
                categories.append(cat)

            renderer = QgsCategorizedSymbolRenderer("use_class", categories)
            layer.setRenderer(renderer)
            layer.triggerRepaint()
        except Exception as e:
            QgsMessageLog.logMessage(
                f"Не удалось применить стиль к вектору: {e}",
                "GeoAI", Qgis.Warning
            )

    def _on_error(self, message: str):
        """Обработчик завершения сегментации с ошибкой."""
        self.progress_bar.setVisible(False)
        self._set_ui_enabled(True)
        QMessageBox.critical(self, "Ошибка сегментации", message)
        QgsMessageLog.logMessage(
            f"Ошибка:\n{message}", "GeoAI", Qgis.Critical
        )

    def _set_ui_enabled(self, enabled: bool):
        """Управление доступностью элементов интерфейса."""
        widgets = (
            self.raster_combo, self.region_edit, self.district_edit,
            self.btn_select_model, self.crs_widget, self.buttonBox
        )
        for w in widgets:
            w.setEnabled(enabled)