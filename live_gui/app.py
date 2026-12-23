"""Entry point for the Bayesian Inference GUI.

Wayland-first on Linux: when a Wayland session is detected and the user has
not explicitly selected a Qt platform plugin, ``QT_QPA_PLATFORM=wayland`` is
selected before PySide6 is imported.  ``--offscreen`` runs headless (used by
the automated GUI tests).  No X11/xcb platform is ever forced.
"""

import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _configure_qt_platform(argv):
    """Select a Qt platform plugin before PySide6/Qt is imported.

    Returns the effective platform string and mutates ``argv`` to remove the
    GUI-only ``--offscreen`` flag.
    """
    offscreen = "--offscreen" in argv
    if offscreen:
        argv[:] = [a for a in argv if a != "--offscreen"]

    explicit = os.environ.get("QT_QPA_PLATFORM")
    if explicit:
        return explicit

    if offscreen or os.environ.get("BAYES_GUI_OFFSCREEN") == "1":
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        return "offscreen"

    if sys.platform.startswith("linux"):
        wayland_display = os.environ.get("WAYLAND_DISPLAY")
        session_type = os.environ.get("XDG_SESSION_TYPE", "").lower()
        if wayland_display or session_type == "wayland":
            # User is on Wayland (or a Wayland session with a nested
            # compositor) - use the native Wayland backend, never xcb.
            os.environ["QT_QPA_PLATFORM"] = "wayland"
            return "wayland"

    return "default"


def main():
    platform = _configure_qt_platform(sys.argv)

    try:
        import pyqtgraph  # noqa: F401
    except ImportError:
        print(
            "Missing dependency: pyqtgraph.\n"
            "Install it with:  python3 -m pip install pyqtgraph\n"
            "(PySide6, numpy and scipy are required as well.)",
            file=sys.stderr,
        )
        return 2

    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from .theme import apply_app_theme
    from .main_window import MainWindow

    app = QApplication(sys.argv)
    app.setOrganizationName("ExperimentalDesignAI")
    app.setApplicationName("BayesianInferenceGUI")
    app.setApplicationDisplayName("Bayesian Adjoint-based Optimization")
    try:
        app.setDesktopFileName("bayesian-inference-gui")
    except Exception:
        pass

    font = QFont()
    font.setPointSize(10)
    app.setFont(font)
    apply_app_theme(app)

    window = MainWindow()
    window.show()
    print(
        f"Bayesian Inference GUI running on Qt platform '{app.platformName()}' "
        f"(requested '{platform}')",
        flush=True,
    )
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
