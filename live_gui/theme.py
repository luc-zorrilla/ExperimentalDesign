"""Theme for the Bayesian Inference GUI."""

BG = "#1a1a2e"
PLOT_BG = "#16213e"
TEXT = "#eaeaea"
MUTED = "#888888"
BORDER = "#333355"
BLUE = "#4a9eff"
GREEN = "#4ade80"
RED = "#f87171"
ORANGE = "#fb923c"
PURPLE = "#a78bfa"
CYAN = "#22d3ee"
PALETTE = [BLUE, GREEN, RED, ORANGE, PURPLE, CYAN]

DARK_QSS = f"""
QMainWindow, QWidget {{
    background-color: {BG};
    color: {TEXT};
    font-family: 'Segoe UI', 'Helvetica', sans-serif;
    font-size: 13px;
}}
QTabWidget::pane {{
    border: 1px solid {BORDER};
    background-color: {PLOT_BG};
}}
QTabBar::tab {{
    background-color: {BG};
    color: {MUTED};
    padding: 8px 16px;
    border: 1px solid {BORDER};
    border-bottom: none;
}}
QTabBar::tab:selected {{
    background-color: {PLOT_BG};
    color: {TEXT};
}}
QTabBar::tab:hover {{
    color: {TEXT};
}}
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 4px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: bold;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}}
QPushButton {{
    background-color: {BLUE};
    color: white;
    border: none;
    padding: 6px 12px;
    border-radius: 4px;
    font-weight: bold;
}}
QPushButton:hover {{
    background-color: #6bb0ff;
}}
QPushButton:pressed {{
    background-color: #3a8eef;
}}
QPushButton:disabled {{
    background-color: {MUTED};
    color: {BG};
}}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
    background-color: {PLOT_BG};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 4px;
    border-radius: 4px;
}}
QSlider::groove:horizontal {{
    height: 6px;
    background: {BORDER};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    width: 14px;
    height: 14px;
    margin: -4px 0;
    background: {BLUE};
    border-radius: 7px;
}}
QLabel {{
    color: {TEXT};
}}
QStatusBar {{
    background-color: {BG};
    color: {MUTED};
}}
"""


def apply_app_theme(app):
    app.setStyleSheet(DARK_QSS)