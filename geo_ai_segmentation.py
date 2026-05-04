# -*- coding: utf-8 -*-
"""
Основной класс плагина GeoAI Segmentation.
Добавляет пункт меню и иконку на тулбар QGIS.
"""

import os

from qgis.PyQt.QtWidgets import QAction, QMessageBox
from qgis.PyQt.QtGui import QIcon
from qgis.core import QgsProject, QgsRasterLayer

from .geo_ai_segmentation_dialog import GeoAISegmentationDialog


class GeoAISegmentationPlugin:

    def __init__(self, iface):
        self.iface      = iface
        self.plugin_dir = os.path.dirname(__file__)
        self.actions    = []
        self.menu       = "&Geo AI Segmentation"
        self.dialog     = None

    # ------------------------------------------------------------------ #
    def add_action(self, icon_path, text, callback,
                   enabled_flag=True, add_to_menu=True,
                   add_to_toolbar=True, status_tip=None,
                   whats_this=None, parent=None):

        icon   = QIcon(icon_path)
        action = QAction(icon, text, parent)
        action.triggered.connect(callback)
        action.setEnabled(enabled_flag)

        if status_tip:
            action.setStatusTip(status_tip)
        if whats_this:
            action.setWhatsThis(whats_this)
        if add_to_toolbar:
            self.iface.addToolBarIcon(action)
        if add_to_menu:
            self.iface.addPluginToMenu(self.menu, action)

        self.actions.append(action)
        return action

    def initGui(self):
        """Регистрирует кнопку в интерфейсе QGIS."""
        icon_path = os.path.join(self.plugin_dir, "icon.png")
        self.add_action(
            icon_path,
            text="Сегментация снимка",
            callback=self.run,
            parent=self.iface.mainWindow(),
        )

    def unload(self):
        """Удаляет плагин из интерфейса QGIS."""
        for action in self.actions:
            self.iface.removePluginMenu(self.menu, action)
            self.iface.removeToolBarIcon(action)

    def run(self):
        """Открывает диалог сегментации (если есть хотя бы один растр)."""
        raster_layers = [
            layer
            for layer in QgsProject.instance().mapLayers().values()
            if isinstance(layer, QgsRasterLayer)
        ]

        if not raster_layers:
            QMessageBox.warning(
                self.iface.mainWindow(),
                "Предупреждение",
                "Нет открытых растровых слоёв.\n"
                "Откройте спутниковый снимок и повторите попытку.",
            )
            return

        self.dialog = GeoAISegmentationDialog(
            self.iface.mainWindow(), self.iface
        )
        self.dialog.show()
        