# -*- coding: utf-8 -*-
"""
Инициализация плагина GeoAI Segmentation.

ВАЖНО: тяжёлые библиотеки (torch, rasterio, geopandas и т.д.)
НЕ импортируются здесь — только в момент запуска сегментации.
Это позволяет плагину загружаться в QGIS даже если torch установлен
не там, где ожидает QGIS, или установлен частично.
"""

import sys
import os


def _fix_sys_path():
    """
    Ставит пользовательский site-packages выше системного.

    QGIS добавляет свой Python в начало sys.path, из-за чего
    при наличии torch в системном Python312 (неполная копия внутри QGIS)
    он перекрывает torch, установленный через pip в AppData.

    Решение: переносим AppData\\...\\site-packages в начало списка.
    """
    user_sp = os.path.join(
        os.environ.get("APPDATA", ""),
        "Python", f"Python{sys.version_info.major}{sys.version_info.minor}",
        "site-packages"
    )
    if user_sp and os.path.isdir(user_sp) and user_sp not in sys.path:
        sys.path.insert(0, user_sp)
        return

    # Дополнительно: если путь уже есть, но не первый — поднимаем его
    if user_sp in sys.path:
        sys.path.remove(user_sp)
        sys.path.insert(0, user_sp)


_fix_sys_path()


# noinspection PyPep8Naming
def classFactory(iface):
    """Точка входа QGIS — создаёт экземпляр плагина."""
    from .geo_ai_segmentation import GeoAISegmentationPlugin
    return GeoAISegmentationPlugin(iface)