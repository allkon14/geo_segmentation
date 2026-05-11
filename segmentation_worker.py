# -*- coding: utf-8 -*-
"""
Воркер сегментации спутниковых снимков на основе нейронной сети
DeepLabV3+. Выполняется в отдельном потоке QThread для предотвращения
блокировки интерфейса QGIS во время выполнения inference.

Пайплайн обработки:
    1. Чтение пикселей растрового слоя через QgsRasterDataProvider.
    2. Нормализация изображения по статистикам ImageNet.
    3. Семантическая сегментация методом скользящего окна с усреднением
       вероятностей в зонах перекрытия.
    4. Постобработка результата: заполнение фоновых пикселей и
       медианная фильтрация для удаления артефактов.
    5. Сохранение классификационной карты в GeoTIFF.
    6. Векторизация результата с фильтрацией по минимальной площади.
"""

import os
import sys
import tempfile
import numpy as np

from qgis.PyQt.QtCore import QObject, pyqtSignal
from qgis.core import (
    QgsMessageLog, Qgis, QgsRasterLayer,
    QgsCoordinateReferenceSystem,
    QgsRasterBlock, QgsRectangle, QgsPointXY,
)


# Система координат, используемая по умолчанию при отсутствии
# явного указания со стороны вызывающего кода
DEFAULT_CRS_EPSG = 3395


def log(msg: str, level=Qgis.Info):
    """Запись сообщения в журнал QGIS, вкладка GeoAI."""
    QgsMessageLog.logMessage(str(msg), "GeoAI", level)


def _ensure_user_packages_first():
    """
    Установка приоритета пользовательских пакетов Python в sys.path.
    Необходимо для корректной работы установленных через pip библиотек
    (torch, rasterio, geopandas) при наличии конфликтующих копий
    в системной директории QGIS.
    """
    user_sp = os.path.join(
        os.environ.get("APPDATA", ""),
        "Python",
        f"Python{sys.version_info.major}{sys.version_info.minor}",
        "site-packages"
    )
    if user_sp and os.path.isdir(user_sp):
        if user_sp in sys.path:
            sys.path.remove(user_sp)
        sys.path.insert(0, user_sp)


# Цветовая палитра классов для визуализации результатов сегментации
CLASS_COLORS_RGB = {
    1: (255, 255,   0),   # Поле
    2: (200, 200,   0),   # Залежь
    3: (  0, 255,   0),   # ДКР - редкие кусты
    4: (  0, 200,   0),   # ДКР - кусты и деревья
    5: (  0, 100,   0),   # Лес
    6: (  0,   0, 255),   # Вода
    7: (255,   0,   0),   # Антропогенные
}

# Параметры нормализации изображения, соответствующие предобученным
# на наборе данных ImageNet весам энкодера ResNet-50
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class SegmentationWorker(QObject):
    """
    Класс-исполнитель сегментации в отдельном потоке.

    Сигналы:
        finished(str, str): пути к векторному и растровому
            результатам сегментации.
        error(str): текст ошибки с трассировкой стека.
        progress(int): значение прогресса выполнения от 0 до 100.
    """

    finished = pyqtSignal(str, str)
    error    = pyqtSignal(str)
    progress = pyqtSignal(int)

    # Параметры архитектуры модели и алгоритма сегментации
    NUM_CLASSES = 8       # количество классов сегментации (включая фон)
    TILE_SIZE   = 256     # размер тайла скользящего окна, пикселей
    OVERLAP     = 64      # размер зоны перекрытия тайлов, пикселей
    MIN_AREA_HA = 0.1     # минимальная площадь полигона, гектары
    NODATA      = 255     # значение пикселя для областей без данных

    CLASS_NAMES = {
        1: "Поле",
        2: "Залежь",
        3: "ДКР - редкие кусты",
        4: "ДКР - кусты и деревья",
        5: "Лес",
        6: "Вода",
        7: "Антропогенные",
    }

    def __init__(self, raster_layer, region: str, district: str,
                 model_path=None, target_crs=None):
        """
        Инициализация воркера. Вызывается в главном потоке, поскольку
        QgsRasterLayer не является потокобезопасным объектом.

        Args:
            raster_layer: растровый слой QGIS для сегментации.
            region: наименование области (атрибут векторного слоя).
            district: наименование района (атрибут векторного слоя).
            model_path: путь к файлу весов модели; при None используется
                первый найденный .pth файл в директории models/.
            target_crs: целевая система координат для выходных слоёв
                (объект QgsCoordinateReferenceSystem). При None
                наследуется CRS исходного растрового слоя, что
                обеспечивает идентичность координатных систем входа и
                выхода без выполнения перепроецирования.
        """
        super().__init__()
        self.region      = region
        self.district    = district
        self.model_path  = model_path

        # Определение целевой CRS. Приоритет имеет CRS, явно указанная
        # пользователем; при её отсутствии используется CRS исходного
        # растрового слоя, что гарантирует геометрическое соответствие
        # результата сегментации входному изображению.
        if target_crs is not None and target_crs.isValid():
            source_crs = target_crs
        else:
            source_crs = raster_layer.crs()

        self._target_epsg = source_crs.postgisSrid()
        self._target_authid = source_crs.authid()
        # WKT в формате WKT1_GDAL — совместим с GDAL/rasterio/geopandas
        # без необходимости обращения к базе данных PROJ
        from qgis.core import QgsCoordinateReferenceSystem
        self._target_wkt = source_crs.toWkt(
            QgsCoordinateReferenceSystem.WKT1_GDAL
        )

        # Чтение метаданных и пиксельных данных растрового слоя
        # выполняется в главном потоке для гарантии корректности
        self._layer_name  = raster_layer.name()
        self._geo_info    = self._extract_geo_info(raster_layer)
        self._image_array = self._read_pixels_via_qgis(raster_layer)

    def _extract_geo_info(self, layer: QgsRasterLayer) -> dict:
        """
        Извлечение метаданных геопривязки из растрового слоя QGIS.

        Использование данных слоя, а не файла на диске, обеспечивает
        корректность координат для виртуальных и перепроецированных слоёв.

        Returns:
            dict: словарь с границами, размерами и параметрами пикселей.
        """
        extent    = layer.extent()
        width_px  = layer.width()
        height_px = layer.height()
        pixel_w   = extent.width()  / width_px
        pixel_h   = extent.height() / height_px

        log(f"Геопривязка слоя '{layer.name()}':")
        log(f"  Целевая CRS: {self._target_authid}")
        log(f"  Extent: ({extent.xMinimum():.4f}, {extent.yMinimum():.4f}) → "
            f"({extent.xMaximum():.4f}, {extent.yMaximum():.4f})")
        log(f"  Размер: {width_px} x {height_px}")
        log(f"  Пиксель: {pixel_w:.8f} x {pixel_h:.8f}")

        return dict(
            x_min     = extent.xMinimum(),
            y_max     = extent.yMaximum(),
            pixel_w   = pixel_w,
            pixel_h   = pixel_h,
            width_px  = width_px,
            height_px = height_px,
        )

    @staticmethod
    def _read_pixels_via_qgis(layer: QgsRasterLayer) -> np.ndarray:
        """
        Чтение пиксельных данных через интерфейс QgsRasterDataProvider.

        Использование API QGIS для доступа к пикселям обеспечивает
        соответствие координат и пиксельных данных независимо от типа
        источника растра (физический файл, виртуальный слой, WMS).

        Преобразование байтового потока в массив numpy выполняется
        через np.frombuffer для оптимизации производительности на
        растрах большого размера.

        Returns:
            np.ndarray: массив формы (H, W, 3) типа float32 со значениями
                в диапазоне [0, 255].
        """
        provider = layer.dataProvider()
        width    = layer.width()
        height   = layer.height()
        extent   = layer.extent()
        n_bands  = provider.bandCount()

        log(f"Чтение пикселей через QGIS DataProvider:")
        log(f"  Каналов в слое: {n_bands}, размер: {width} x {height}")

        # Для RGB-снимков читаются первые три канала; для одноканальных
        # данных канал дублируется в трёх измерениях
        bands_to_read = [1, 2, 3] if n_bands >= 3 else [1]

        # Соответствие констант QGIS типам данных numpy
        dtype_map = {
            1: np.uint8, 2: np.uint16, 3: np.int16,
            4: np.uint32, 5: np.int32, 6: np.float32, 7: np.float64,
        }

        channels = []
        for band in bands_to_read:
            block = provider.block(band, extent, width, height)
            raw_bytes = bytes(block.data())
            dtype = dtype_map.get(int(block.dataType()), np.uint8)

            arr = np.frombuffer(raw_bytes, dtype=dtype)

            # Приведение значений каналов к диапазону [0, 255]
            # для соответствия 8-битному формату обучающих данных
            if dtype != np.uint8:
                arr = arr.astype(np.float32)
                mn, mx = arr.min(), arr.max()
                if mx > mn:
                    arr = (arr - mn) / (mx - mn) * 255.0
                else:
                    arr = np.zeros_like(arr)

            arr = arr.reshape(height, width).astype(np.float32)
            channels.append(arr)

        if len(channels) == 1:
            channels = [channels[0], channels[0], channels[0]]

        image = np.stack(channels, axis=2)
        log(f"  Прочитано: shape={image.shape}, "
            f"min={image.min():.1f}, max={image.max():.1f}")
        return image

    def run(self):
        """
        Основной метод выполнения сегментации. Вызывается через
        механизм сигналов QThread.started → SegmentationWorker.run.
        """
        try:
            _ensure_user_packages_first()

            import torch
            import rasterio
            from rasterio.crs import CRS
            from rasterio.transform import from_origin

            log("=" * 50)
            log(f"Сегментация слоя '{self._layer_name}'")

            # Загрузка нейросетевой модели и определение устройства
            model_path = self._resolve_model_path()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            log(f"Устройство вычислений: {device}")
            self.progress.emit(5)
            model = self._load_model(model_path, device)

            # Нормализация изображения для подачи в нейронную сеть
            self.progress.emit(10)
            image = self._image_array.astype(np.float32) / 255.0
            image = (image - IMAGENET_MEAN) / IMAGENET_STD
            H, W, _ = image.shape
            log(f"Размер массива снимка: {H} x {W} x 3")

            # Сегментация методом скользящего окна
            log("Запуск inference (скользящее окно)...")
            final_map = self._sliding_window(model, image, device)
            unique, counts = np.unique(final_map, return_counts=True)
            log(f"Распределение классов: "
                f"{dict(zip(unique.tolist(), counts.tolist()))}")
            self.progress.emit(80)

            # Формирование аффинного преобразования для геопривязки.
            # Координаты и размер пикселя берутся из метаданных исходного
            # растрового слоя, что обеспечивает точное геометрическое
            # соответствие результата сегментации входному изображению.
            geo = self._geo_info
            transform = from_origin(
                geo["x_min"], geo["y_max"],
                geo["pixel_w"], geo["pixel_h"],
            )

            # Запись классификационной карты в формате GeoTIFF.
            # CRS записывается через сопутствующие файлы .prj и .aux.xml,
            # содержащие WKT-описание проекции исходного снимка.
            # Эти файлы автоматически считываются rasterio и QGIS при
            # открытии .tif и не требуют обращения GDAL к базе данных PROJ.
            tmp_raster = tempfile.NamedTemporaryFile(
                suffix=".tif", delete=False, prefix="geoai_seg_"
            ).name

            log(f"Запись GeoTIFF: {tmp_raster}")
            log(f"  CRS наследуется от исходного слоя: {self._target_authid}")
            log(f"  Transform: {transform}")
            log(f"  Размер: {geo['width_px']} x {geo['height_px']}")

            # Запись пикселей и аффинного преобразования
            write_meta = {
                "driver":    "GTiff",
                "dtype":     "uint8",
                "count":     1,
                "nodata":    self.NODATA,
                "transform": transform,
                "width":     geo["width_px"],
                "height":    geo["height_px"],
                "compress":  "lzw",
                "tiled":     True,
            }
            with rasterio.open(tmp_raster, "w", **write_meta) as dst:
                dst.write(final_map, 1)

            # Сохранение CRS в сопутствующие файлы
            crs_wkt = self._target_wkt

            # .prj файл — стандарт ESRI, используется rasterio и QGIS
            prj_path = tmp_raster[:-4] + ".prj"
            with open(prj_path, "w", encoding="utf-8") as f:
                f.write(crs_wkt)
            log(f"  CRS записана в: {prj_path}")

            # .aux.xml — формат GDAL для дополнительных метаданных,
            # обеспечивает корректное чтение CRS через rasterio
            aux_path = tmp_raster + ".aux.xml"
            aux_xml = (
                '<PAMDataset>\n'
                f'  <SRS>{crs_wkt}</SRS>\n'
                '</PAMDataset>\n'
            )
            with open(aux_path, "w", encoding="utf-8") as f:
                f.write(aux_xml)
            log(f"  Метаданные записаны в: {aux_path}")

            # Контроль корректности записанной геопривязки
            with rasterio.open(tmp_raster) as verify:
                log(f"Верификация GeoTIFF:")
                log(f"  CRS: {verify.crs}")
                log(f"  Bounds: {verify.bounds}")

            # Векторизация результата сегментации с использованием
            # той же CRS, что и у исходного растра
            self.progress.emit(85)
            tmp_vector = tempfile.NamedTemporaryFile(
                suffix=".gpkg", delete=False, prefix="geoai_seg_"
            ).name
            self._raster_to_polygons(tmp_raster, tmp_vector, crs_wkt)

            self.progress.emit(100)
            log("Сегментация завершена успешно")
            log("=" * 50)
            self.finished.emit(tmp_vector, tmp_raster)

        except Exception:
            import traceback
            tb = traceback.format_exc()
            log(f"Ошибка выполнения:\n{tb}", Qgis.Critical)
            self.error.emit(tb)

    def _resolve_model_path(self) -> str:
        """
        Определение пути к файлу весов модели.
        Приоритет: путь, заданный пользователем, → автопоиск в models/.
        """
        if self.model_path and os.path.isfile(self.model_path):
            return self.model_path

        plugin_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(plugin_dir, "models")
        log(f"Поиск модели в каталоге: {models_dir}")

        if os.path.isdir(models_dir):
            for fname in sorted(os.listdir(models_dir)):
                if fname.endswith(".pth"):
                    found = os.path.join(models_dir, fname)
                    log(f"Найдена модель: {found}")
                    return found

        raise FileNotFoundError(
            f"Файл модели не найден в {models_dir}\n"
            "Поместите .pth-файл в папку models/ или укажите путь "
            "через диалог выбора."
        )

    def _load_model(self, model_path: str, device):
        """
        Создание архитектуры DeepLabV3+ с энкодером ResNet-50 и
        загрузка обученных весов из чекпоинта.

        Поддерживаются форматы чекпоинтов: непосредственно state_dict,
        словарь с ключом 'model_state_dict' или 'state_dict'.
        """
        import torch
        import segmentation_models_pytorch as smp

        log(f"Архитектура: DeepLabV3+/ResNet-50, классов: {self.NUM_CLASSES}")
        model = smp.DeepLabV3Plus(
            encoder_name    = "resnet50",
            encoder_weights = None,
            classes         = self.NUM_CLASSES,
            activation      = None,
        )

        state = torch.load(model_path, map_location=device, weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        elif isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]

        model.load_state_dict(state)
        model.eval()
        model.to(device)

        log(f"Параметров модели: {sum(p.numel() for p in model.parameters()):,}")
        return model

    def _sliding_window(self, model, image: np.ndarray, device) -> np.ndarray:
        """
        Сегментация изображения методом скользящего окна.

        Алгоритм:
            1. Дополнение изображения по периметру методом отражения
               для обработки граничных пикселей и обеспечения
               кратности размерам тайла.
            2. Последовательная подача тайлов в модель с шагом stride
               (учитывается зона перекрытия OVERLAP).
            3. Накопление вероятностных карт классов с усреднением
               в областях перекрытия для устранения граничных артефактов.
            4. Обрезка результата до исходных размеров изображения.
            5. Постобработка: заполнение фоновых пикселей значениями
               ближайшего непустого класса и медианная фильтрация
               для подавления одиночных шумовых пикселей.

        Returns:
            np.ndarray: карта классов размера (H, W) типа uint8.
        """
        import torch

        H, W, _ = image.shape
        stride = self.TILE_SIZE - self.OVERLAP

        # Расчёт необходимого паддинга для покрытия всех краёв
        # изображения с учётом размера тайла и зоны перекрытия
        pad_h = (stride - (H % stride)) % stride + self.OVERLAP
        pad_w = (stride - (W % stride)) % stride + self.OVERLAP

        # Симметричный паддинг методом отражения для предоставления
        # модели реалистичного контекста на границах изображения
        image_padded = np.pad(
            image,
            ((self.OVERLAP, pad_h), (self.OVERLAP, pad_w), (0, 0)),
            mode="reflect"
        )
        Hp, Wp, _ = image_padded.shape
        log(f"Размер с паддингом: {H}x{W} → {Hp}x{Wp}")

        # Накопительные массивы для усреднения вероятностей
        prob_map  = np.zeros((self.NUM_CLASSES, Hp, Wp), dtype=np.float32)
        count_map = np.zeros((Hp, Wp), dtype=np.float32)

        # Координаты верхних левых углов всех тайлов
        ys = list(range(0, Hp - self.TILE_SIZE + 1, stride))
        xs = list(range(0, Wp - self.TILE_SIZE + 1, stride))
        total = len(ys) * len(xs)
        done  = 0
        log(f"Тайлов к обработке: {total} "
            f"(размер={self.TILE_SIZE}, перекрытие={self.OVERLAP})")

        for y in ys:
            for x in xs:
                tile = image_padded[y:y + self.TILE_SIZE,
                                    x:x + self.TILE_SIZE, :]

                # Преобразование тайла в формат тензора PyTorch (C, H, W)
                t = torch.tensor(
                    np.ascontiguousarray(np.transpose(tile, (2, 0, 1)))
                ).unsqueeze(0).to(device)

                # Inference с применением softmax для получения
                # вероятностного распределения по классам
                with torch.no_grad():
                    probs = torch.softmax(model(t), dim=1)
                    probs = probs.squeeze(0).cpu().numpy()

                # Аккумуляция вероятностей и счётчика наложений
                prob_map[:, y:y + self.TILE_SIZE,
                            x:x + self.TILE_SIZE] += probs
                count_map[y:y + self.TILE_SIZE,
                          x:x + self.TILE_SIZE]   += 1

                done += 1
                self.progress.emit(10 + int(done / total * 70))

        # Усреднение вероятностей в зонах перекрытия тайлов
        count_map[count_map == 0] = 1
        prob_map /= count_map

        # Обрезка результата до исходного размера изображения
        prob_map = prob_map[:, self.OVERLAP:self.OVERLAP + H,
                               self.OVERLAP:self.OVERLAP + W]

        # Получение карты классов как argmax по вероятностям
        final_map = np.argmax(prob_map, axis=0).astype(np.uint8)

        # Постобработка для повышения качества карты сегментации
        try:
            from scipy.ndimage import distance_transform_edt
            import cv2

            # Заполнение фоновых пикселей значениями ближайшего
            # непустого класса для устранения "дыр" внутри объектов
            bg_mask = (final_map == 0)
            if bg_mask.any():
                _, nearest_idx = distance_transform_edt(
                    bg_mask, return_indices=True
                )
                filled = final_map[nearest_idx[0], nearest_idx[1]]
                final_map[bg_mask] = filled[bg_mask]
                log(f"Заполнено фоновых пикселей: {int(bg_mask.sum()):,}")

            # Медианная фильтрация для подавления одиночных
            # шумовых пикселей и сглаживания границ объектов
            final_map = cv2.medianBlur(final_map, 5)

        except ImportError:
            log("Библиотеки scipy/cv2 не найдены, "
                "постобработка пропущена", Qgis.Warning)

        # Маркировка фоновых пикселей значением NoData
        final_map[final_map == 0] = self.NODATA
        return final_map

    def _raster_to_polygons(self, raster_path: str,
                             vector_path: str,
                             crs_wkt: str = None) -> None:
        """
        Векторизация классификационной карты в полигональные объекты.

        Алгоритм:
            1. Извлечение контуров областей с одинаковой меткой класса
               средствами rasterio.features.shapes.
            2. Формирование GeoDataFrame с геометриями и атрибутами.
            3. Фильтрация полигонов по минимальной площади для удаления
               мелких артефактов сегментации.
            4. Назначение атрибутов: наименование класса, регион, район.
            5. Сохранение в формате GeoPackage с целевой CRS.

        Args:
            raster_path: путь к временному GeoTIFF с картой классов.
            vector_path: путь для сохранения векторного результата.
            crs_wkt: WKT-описание целевой CRS. При None извлекается
                из QGIS API.
        """
        import rasterio
        import geopandas as gpd
        from rasterio.features import shapes
        from shapely.geometry import shape

        log("Векторизация результата сегментации")

        with rasterio.open(raster_path) as src:
            image     = src.read(1)
            mask      = image != src.nodata
            transform = src.transform

        # Использование WKT целевой CRS, унаследованной от исходного
        # растрового слоя при инициализации воркера
        if crs_wkt is None:
            crs_wkt = self._target_wkt

        gpd_crs = crs_wkt
        log(f"  CRS векторного слоя: {self._target_authid}")
        log(f"  Валидных пикселей: {int(mask.sum()):,}")

        # Извлечение контуров областей одного класса
        records = []
        for geom, value in shapes(image, mask=mask, transform=transform):
            cls = int(value)
            if cls == 0:
                continue
            records.append({"geometry": shape(geom), "use_class": cls})

        log(f"Извлечено полигонов: {len(records)}")
        if not records:
            raise RuntimeError(
                "Не выделено ни одного объекта.\n"
                "Проверьте корректность входного снимка и файла модели."
            )

        gdf = gpd.GeoDataFrame(records, crs=gpd_crs)

        # Фильтрация по минимальной площади полигона (в гектарах)
        gdf["area"] = gdf.geometry.area / 10_000
        before = len(gdf)
        gdf = gdf[gdf["area"] >= self.MIN_AREA_HA].copy()
        log(f"После фильтрации >= {self.MIN_AREA_HA} га: "
            f"{len(gdf)} из {before}")

        if gdf.empty:
            raise RuntimeError(
                f"Все полигоны меньше минимальной площади {self.MIN_AREA_HA} га.\n"
                "Скорректируйте параметр MIN_AREA_HA."
            )

        # Назначение атрибутивных характеристик объектов
        gdf["Name"]     = "БМК КРС + ЗГ"
        gdf["Region"]   = self.region
        gdf["District"] = self.district
        gdf["use_type"] = gdf["use_class"].map(self.CLASS_NAMES)
        gdf = gdf.reset_index(drop=True)

        log(f"Итоговое количество объектов: {len(gdf)}, "
            f"классы: {sorted(gdf['use_class'].unique().tolist())}")

        # Сохранение в формате GeoPackage
        gdf.to_file(vector_path, driver="GPKG")
        log(f"Векторный слой сохранён: {vector_path}")