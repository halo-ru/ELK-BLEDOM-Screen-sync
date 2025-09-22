import sys
import asyncio
import configparser
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import ImageGrab, Image
from bleak import BleakClient

from PySide6.QtCore import Qt, QTimer, QSize
from qasync import asyncSlot
from PySide6.QtGui import QAction, QIcon, QPixmap
from PySide6.QtWidgets import QStyle
from PySide6.QtWidgets import (
    QApplication, QWidget, QSystemTrayIcon, QMenu, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QLineEdit, QSpinBox, QDoubleSpinBox, QCheckBox,
    QPushButton, QMessageBox, QGroupBox
)

from qasync import QEventLoop
from pathlib import Path

if getattr(sys, 'frozen', False):
    BASE_DIR = Path(sys.executable).parent
else:
    BASE_DIR = Path(__file__).parent

CONFIG_PATH = BASE_DIR / "config.ini"

print("Использую конфиг:", CONFIG_PATH)

@dataclass
class AppConfig:
    
    address: str = "AA:BB:CC:DD:EE:FF"
    write_char_uuid: str = "0000ffe1-0000-1000-8000-00805f9b34fb"
    
    downscale_width: int = 32
    downscale_height: int = 18
    k: int = 4
    kmeans_iters: int = 6
    ema_alpha: float = 0.4
    min_change: int = 10
    poll_sec: float = 0.25
    luma_boost_min: int = 8
    safe_dark_gray: int = 8
    enable_saturate: bool = True
    saturate_factor: float = 1.25
    enable_linear_boost: bool = True
    linear_boost_factor: float = 1.15
    enable_gamma: bool = False
    gamma: float = 0.9

    def to_configparser(self) -> configparser.ConfigParser:
        cfg = configparser.ConfigParser()
        cfg['BLE'] = {
            'address': self.address,
            'write_char_uuid': self.write_char_uuid,
        }
        cfg['Processing'] = {
            'downscale_width': str(self.downscale_width),
            'downscale_height': str(self.downscale_height),
            'k': str(self.k),
            'kmeans_iters': str(self.kmeans_iters),
            'ema_alpha': str(self.ema_alpha),
            'min_change': str(self.min_change),
            'poll_sec': str(self.poll_sec),
            'luma_boost_min': str(self.luma_boost_min),
            'safe_dark_gray': str(self.safe_dark_gray),
            'enable_saturate': str(self.enable_saturate),
            'saturate_factor': str(self.saturate_factor),
            'enable_linear_boost': str(self.enable_linear_boost),
            'linear_boost_factor': str(self.linear_boost_factor),
            'enable_gamma': str(self.enable_gamma),
            'gamma': str(self.gamma),
        }
        return cfg

    @staticmethod
    def from_file(path: Path) -> 'AppConfig':
        if not path.exists():
            cfg = AppConfig()
            cfg.save(path)
            return cfg
        p = configparser.ConfigParser()
        p.read(path, encoding='utf-8')
        def g(section, key, cast, default):
            try:
                if cast is bool:
                    return p.getboolean(section, key)
                if cast is int:
                    return p.getint(section, key)
                if cast is float:
                    return p.getfloat(section, key)
                return p.get(section, key)
            except Exception:
                return default
        return AppConfig(
            address=g('BLE','address',str,'AA:BB:CC:DD:EE:FF'),
            write_char_uuid=g('BLE','write_char_uuid',str,'0000ffe1-0000-1000-8000-00805f9b34fb'),
            downscale_width=g('Processing','downscale_width',int,32),
            downscale_height=g('Processing','downscale_height',int,18),
            k=g('Processing','k',int,4),
            kmeans_iters=g('Processing','kmeans_iters',int,6),
            ema_alpha=g('Processing','ema_alpha',float,0.4),
            min_change=g('Processing','min_change',int,10),
            poll_sec=g('Processing','poll_sec',float,0.25),
            luma_boost_min=g('Processing','luma_boost_min',int,8),
            safe_dark_gray=g('Processing','safe_dark_gray',int,8),
            enable_saturate=g('Processing','enable_saturate',bool,True),
            saturate_factor=g('Processing','saturate_factor',float,1.25),
            enable_linear_boost=g('Processing','enable_linear_boost',bool,True),
            linear_boost_factor=g('Processing','linear_boost_factor',float,1.15),
            enable_gamma=g('Processing','enable_gamma',bool,False),
            gamma=g('Processing','gamma',float,0.9),
        )

    def save(self, path: Path):
        cfg = self.to_configparser()
        with open(path, 'w', encoding='utf-8') as f:
            cfg.write(f)

def clamp_rgb_tuple(v: Tuple[float, float, float]) -> Tuple[int,int,int]:
    r, g, b = v
    return (
        int(max(0, min(255, round(r)))),
        int(max(0, min(255, round(g)))),
        int(max(0, min(255, round(b))))
    )

def rgb_distance(a: Tuple[int,int,int], b: Tuple[int,int,int]) -> float:
    dr = float(a[0]) - float(b[0])
    dg = float(a[1]) - float(b[1])
    db = float(a[2]) - float(b[2])
    return (0.2126*dr*dr + 0.7152*dg*dg + 0.0722*db*db) ** 0.5

def saturate_rgb(rgb, sat_boost=1.3):
    arr = np.array(rgb, dtype=np.float32) / 255.0
    m = arr.mean()
    arr = m + (arr - m) * float(sat_boost)
    arr = np.clip(arr, 0.0, 1.0)
    arr = (arr * 255.0).round().astype(np.int32)
    return clamp_rgb_tuple(tuple(arr.tolist()))

def boost_rgb(rgb, factor=1.3):
    r, g, b = rgb
    r = min(255, int(round(r * factor)))
    g = min(255, int(round(g * factor)))
    b = min(255, int(round(b * factor)))
    return (r, g, b)

def gamma_rgb(rgb, gamma=0.9):
    inv = 1.0 / max(1e-6, gamma)
    arr = np.array(rgb, dtype=np.float32) / 255.0
    arr = np.power(arr, inv)
    arr = np.clip(arr * 255.0, 0, 255).round().astype(np.int32)
    return clamp_rgb_tuple(tuple(arr.tolist()))

def apply_brightness_pipeline(rgb, cfg: AppConfig):
    out = clamp_rgb_tuple(rgb)
    if cfg.enable_saturate:
        out = saturate_rgb(out, cfg.saturate_factor)
    if cfg.enable_linear_boost:
        out = boost_rgb(out, cfg.linear_boost_factor)
    if cfg.enable_gamma:
        out = gamma_rgb(out, cfg.gamma)
    return clamp_rgb_tuple(out)

def kmeans_dominant_rgb(img: Image.Image, cfg: AppConfig) -> Tuple[int,int,int]:
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize((cfg.downscale_width, cfg.downscale_height), Image.BILINEAR)
    arr = np.array(img, dtype=np.uint8)

    pixels = arr.reshape(-1, 3).astype(np.float32)

    k = max(1, min(cfg.k, pixels.shape[0]))
    rng = np.random.default_rng()
    idx = rng.choice(pixels.shape[0], size=k, replace=False)
    centers = pixels[idx].copy()

    for _ in range(cfg.kmeans_iters):
        dists = np.sum((pixels[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        for ci in range(centers.shape[0]):
            cluster = pixels[labels == ci]
            if cluster.size:
                centers[ci] = cluster.mean(axis=0)

    dists = np.sum((pixels[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(dists, axis=1)
    best_score = -1.0
    best_center = centers[0]
    for ci in range(centers.shape[0]):
        size = int(np.sum(labels == ci))
        if size == 0:
            continue
        center = centers[ci]
        lum = 0.299 * center[0] + 0.587 * center[1] + 0.114 * center[2]
        score = size * (1.0 + lum / 255.0)
        if score > best_score:
            best_score = score
            best_center = center

    r, g, b = [int(max(0, min(255, round(c)))) for c in best_center]

    if max(r, g, b) < cfg.luma_boost_min:
        return (r, g, b)

    return (r, g, b)

class BLEWorker:
    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.client: Optional[BleakClient] = None
        self._running = False
        self.last_sent_rgb: Optional[Tuple[int,int,int]] = None
        self.ema_rgb: Optional[np.ndarray] = None

    @property
    def running(self) -> bool:
        return self._running

    async def start(self):
        if self._running:
            return
        self._running = True
        self.last_sent_rgb = None
        self.ema_rgb = None
        try:
            self.client = BleakClient(self.cfg.address)
            await self.client.connect()
            if not self.client.is_connected:
                raise RuntimeError("Не удалось подключиться к устройству!")
        except Exception as e:
            self._running = False
            raise
        asyncio.create_task(self._loop())

    async def stop(self):
        self._running = False
        if self.client is not None:
            try:
                await self.client.disconnect()
            except Exception:
                pass
            self.client = None

        self._running = False
        if self.client is not None:
            try:
                await self.client.__aexit__(None, None, None)
            except Exception:
                pass
            self.client = None

    async def _loop(self):
        assert self.client is not None
        try:
            while self._running:
                try:
                    screenshot = await asyncio.to_thread(ImageGrab.grab)
                    dom_rgb = await asyncio.to_thread(kmeans_dominant_rgb, screenshot, self.cfg)

                    if self.ema_rgb is None:
                        self.ema_rgb = np.array(dom_rgb, dtype=np.float32)
                    else:
                        self.ema_rgb = (
                            self.cfg.ema_alpha * np.array(dom_rgb, dtype=np.float32)
                            + (1.0 - self.cfg.ema_alpha) * self.ema_rgb
                        )

                    ema_tuple = clamp_rgb_tuple(tuple(np.clip(np.round(self.ema_rgb), 0, 255).astype(int)))
                    dist = rgb_distance(dom_rgb, ema_tuple)

                    if self.last_sent_rgb is None or dist >= self.cfg.min_change:
                        out_rgb = apply_brightness_pipeline(ema_tuple, self.cfg)
                        if out_rgb == (0, 0, 0):
                            g = self.cfg.safe_dark_gray
                            out_rgb = (g, g, g)
                        await self._set_color(out_rgb)
                        self.last_sent_rgb = out_rgb
                except Exception:
                    
                    pass

                await asyncio.sleep(self.cfg.poll_sec)
        finally:
            await self.stop()

    async def _set_color(self, rgb: Tuple[int,int,int]):
        if not self.client:
            return
        r, g, b = clamp_rgb_tuple(rgb)
        if (r, g, b) == (0, 0, 0):
            r = g = b = self.cfg.safe_dark_gray
        cmd = bytearray([0x7E, 0x00, 0x05, 0x03, r, g, b, 0x00, 0xEF])
        try:
            await self.client.write_gatt_char(self.cfg.write_char_uuid, cmd, False)
        except Exception:
            
            pass

class SettingsWindow(QWidget):
    def __init__(self, cfg: AppConfig, on_save):
        super().__init__()
        self.setWindowTitle("Настройки — BLE Screen Sync")
        self.cfg = cfg
        self.on_save = on_save
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)

        ble_group = QGroupBox("BLE")
        ble_layout = QGridLayout()
        self.address_edit = QLineEdit(cfg.address)
        self.uuid_edit = QLineEdit(cfg.write_char_uuid)
        ble_layout.addWidget(QLabel("MAC/Address:"), 0, 0)
        ble_layout.addWidget(self.address_edit, 0, 1)
        ble_layout.addWidget(QLabel("Write Char UUID:"), 1, 0)
        ble_layout.addWidget(self.uuid_edit, 1, 1)
        ble_group.setLayout(ble_layout)

        proc_group = QGroupBox("Обработка")
        proc_layout = QGridLayout()
        self.dw = QSpinBox(); self.dw.setRange(4, 512); self.dw.setValue(cfg.downscale_width)
        self.dh = QSpinBox(); self.dh.setRange(4, 512); self.dh.setValue(cfg.downscale_height)
        self.k = QSpinBox(); self.k.setRange(1, 16); self.k.setValue(cfg.k)
        self.kiters = QSpinBox(); self.kiters.setRange(1, 100); self.kiters.setValue(cfg.kmeans_iters)
        self.ema = QDoubleSpinBox(); self.ema.setRange(0.0, 1.0); self.ema.setSingleStep(0.05); self.ema.setValue(cfg.ema_alpha)
        self.minchange = QSpinBox(); self.minchange.setRange(0, 255); self.minchange.setValue(cfg.min_change)
        self.poll = QDoubleSpinBox(); self.poll.setRange(0.02, 5.0); self.poll.setSingleStep(0.01); self.poll.setValue(cfg.poll_sec)
        self.luma = QSpinBox(); self.luma.setRange(0, 255); self.luma.setValue(cfg.luma_boost_min)
        self.safe = QSpinBox(); self.safe.setRange(0, 255); self.safe.setValue(cfg.safe_dark_gray)

        row = 0
        for label, widget in [
            ("Downscale W", self.dw), ("Downscale H", self.dh),
            ("K clusters", self.k), ("KMeans iters", self.kiters),
            ("EMA alpha", self.ema), ("Min Δ (dist)", self.minchange),
            ("Poll sec", self.poll), ("Luma boost min", self.luma),
            ("Safe dark gray", self.safe)
        ]:
            proc_layout.addWidget(QLabel(label+":"), row//2, (row%2)*2)
            proc_layout.addWidget(widget, row//2, (row%2)*2+1)
            row += 1
        proc_group.setLayout(proc_layout)

        fx_group = QGroupBox("Яркость/цвет")
        fx_layout = QGridLayout()
        self.chk_sat = QCheckBox("Saturate"); self.chk_sat.setChecked(cfg.enable_saturate)
        self.sat = QDoubleSpinBox(); self.sat.setRange(0.1, 5.0); self.sat.setSingleStep(0.05); self.sat.setValue(cfg.saturate_factor)
        self.chk_lin = QCheckBox("Linear boost"); self.chk_lin.setChecked(cfg.enable_linear_boost)
        self.lin = QDoubleSpinBox(); self.lin.setRange(0.1, 5.0); self.lin.setSingleStep(0.05); self.lin.setValue(cfg.linear_boost_factor)
        self.chk_gam = QCheckBox("Gamma"); self.chk_gam.setChecked(cfg.enable_gamma)
        self.gam = QDoubleSpinBox(); self.gam.setRange(0.1, 5.0); self.gam.setSingleStep(0.05); self.gam.setValue(cfg.gamma)

        fx_layout.addWidget(self.chk_sat, 0, 0)
        fx_layout.addWidget(self.sat, 0, 1)
        fx_layout.addWidget(self.chk_lin, 1, 0)
        fx_layout.addWidget(self.lin, 1, 1)
        fx_layout.addWidget(self.chk_gam, 2, 0)
        fx_layout.addWidget(self.gam, 2, 1)
        fx_group.setLayout(fx_layout)

        btns = QHBoxLayout()
        save_btn = QPushButton("Сохранить")
        close_btn = QPushButton("Закрыть")
        save_btn.clicked.connect(self.save)
        close_btn.clicked.connect(self.close)
        btns.addStretch(1)
        btns.addWidget(save_btn)
        btns.addWidget(close_btn)

        layout.addWidget(ble_group)
        layout.addWidget(proc_group)
        layout.addWidget(fx_group)
        layout.addLayout(btns)

    def save(self):
        self.cfg.address = self.address_edit.text().strip()
        self.cfg.write_char_uuid = self.uuid_edit.text().strip()
        self.cfg.downscale_width = self.dw.value()
        self.cfg.downscale_height = self.dh.value()
        self.cfg.k = self.k.value()
        self.cfg.kmeans_iters = self.kiters.value()
        self.cfg.ema_alpha = self.ema.value()
        self.cfg.min_change = self.minchange.value()
        self.cfg.poll_sec = self.poll.value()
        self.cfg.luma_boost_min = self.luma.value()
        self.cfg.safe_dark_gray = self.safe.value()
        self.cfg.enable_saturate = self.chk_sat.isChecked()
        self.cfg.saturate_factor = self.sat.value()
        self.cfg.enable_linear_boost = self.chk_lin.isChecked()
        self.cfg.linear_boost_factor = self.lin.value()
        self.cfg.enable_gamma = self.chk_gam.isChecked()
        self.cfg.gamma = self.gam.value()
        try:
            self.cfg.save(CONFIG_PATH)
            self.on_save()
            QMessageBox.information(self, "OK", "Настройки сохранены в config.ini")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось сохранить настройки: {e}")

class TrayApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BLE Screen Sync")
        self.cfg = AppConfig.from_file(CONFIG_PATH)
        self.worker = BLEWorker(self.cfg)

        self.resize(0, 0)

        self.tray = QSystemTrayIcon(self)
        self.tray.setIcon(self._make_icon())
        self.tray.setVisible(True)

        self.menu = QMenu()
        self.action_toggle = QAction("Старт")
        self.action_toggle.triggered.connect(self.toggle_running)
        self.action_settings = QAction("Настройки…")
        self.action_settings.triggered.connect(self.open_settings)
        self.action_quit = QAction("Выход")
        self.action_quit.triggered.connect(self.quit_app)

        self.menu.addAction(self.action_toggle)
        self.menu.addSeparator()
        self.menu.addAction(self.action_settings)
        self.menu.addSeparator()
        self.menu.addAction(self.action_quit)
        self.tray.setContextMenu(self.menu)

        self.settings_win: Optional[SettingsWindow] = None

        self.tooltip_timer = QTimer(self)
        self.tooltip_timer.setInterval(1000)
        self.tooltip_timer.timeout.connect(self._update_tooltip)
        self.tooltip_timer.start()

    def _make_icon(self) -> QIcon:
        
        style = self.style()
        pm = style.standardPixmap(QStyle.SP_ComputerIcon)
        return QIcon(pm)

    def _update_tooltip(self):
        status = "RUNNING" if self.worker.running else "IDLE"
        self.tray.setToolTip(f"BLE Screen Sync — {status}\nDevice: {self.cfg.address}")

    def open_settings(self):
        if self.worker.running:
            QMessageBox.information(self, "Идёт работа", "Остановите работу перед изменением настроек.")
            return
        if self.settings_win is None:
            self.settings_win = SettingsWindow(self.cfg, self._on_settings_saved)
        self.settings_win.show()
        self.settings_win.raise_()
        self.settings_win.activateWindow()

    def _on_settings_saved(self):
        
        if not self.worker.running:
            self.worker = BLEWorker(self.cfg)

    @asyncSlot()
    async def toggle_running(self):
        if not self.worker.running:
            try:
                await self.worker.start()
                self.action_toggle.setText("Стоп")
                self.tray.showMessage("BLE Screen Sync", "Подключено и запущено.", QSystemTrayIcon.Information, 2000)
            except Exception as e:
                QMessageBox.critical(self, "Ошибка", f"Не удалось запустить: {e}")
        else:
            await self.worker.stop()
            self.action_toggle.setText("Старт")
            self.tray.showMessage("BLE Screen Sync", "Остановлено.", QSystemTrayIcon.Information, 1500)

    @asyncSlot()
    async def quit_app(self):
        
        if self.tooltip_timer.isActive():
            self.tooltip_timer.stop()
        if self.worker.running:
            await self.worker.stop()
        self.tray.setVisible(False)
        QApplication.quit()

async def main_async():
    app = QApplication(sys.argv)
    loop = QEventLoop(app)
    asyncio.set_event_loop(loop)

    w = TrayApp()

    app.aboutToQuit.connect(lambda: w.tooltip_timer.stop())

    with loop:
        
        loop.run_forever()

if __name__ == '__main__':
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        pass
