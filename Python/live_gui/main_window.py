"""Main window for the Bayesian Adjoint-based Optimization GUI.

Seven visual tabs walk through the inference workflow:

1. Model & Data      - true simulation and noisy observations
2. Optimization      - objective / gradient / parameter trajectories
3. PCA Posterior     - Laplace (Hessian) posterior samples
4. MCMC              - Metropolis-Hastings chains and posteriors
5. Diagnostics       - objective slice and Hessian eigenvalues
6. Adjoint           - primal fit, data residual and adjoint field
"""

import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QTabWidget, QGroupBox, QLabel, QPushButton, QComboBox, QDoubleSpinBox,
    QSplitter, QScrollArea, QSizePolicy, QTableWidget, QTableWidgetItem,
    QHeaderView
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

import pyqtgraph as pg

from .theme import (
    BG, PLOT_BG, TEXT, MUTED, BORDER, BLUE, GREEN, RED, ORANGE, PURPLE,
    CYAN, PALETTE, DARK_QSS, apply_app_theme
)
from .pipeline import (
    make_problem, optimize_problem, run_pca_sampling,
    run_mcmc_sampling, run_inference,
    make_comparison_problems, compare_models
)

# Global pyqtgraph defaults (dark, antialiased)
pg.setConfigOptions(antialias=True, background=PLOT_BG, foreground=TEXT)


def _color(hex_color, alpha=255):
    c = pg.mkColor(hex_color)
    c.setAlpha(alpha)
    return c


def _brush(hex_color, alpha=255):
    return pg.mkBrush(_color(hex_color, alpha))


def _pen(hex_color, width=2, style=Qt.PenStyle.SolidLine):
    return pg.mkPen(hex_color, width=width, style=style)


MODEL_SPECS = {
    "1D Poisson": {
        "params": [
            # name, true, init, prior_mean, prior_std,
            # true_min, true_max, init_min, init_max, decimals, step
            ("α", 2.0, 1.0, 1.0, 1.0, -100.0, 100.0, -100.0, 100.0, 4, 0.1),
        ],
        "noise_range": (1e-6, 1.0),
        "xlabel": "x",
        "ylabel": "u(x)",
        "adjoint": "−λ″ = source(residual),  λ(0) = λ(1) = 0",
    },
    "Spherical Poisson": {
        "params": [
            ("Q", 1.0, 0.5, 0.5, 1.0, -100.0, 100.0, -100.0, 100.0, 4, 0.1),
        ],
        "noise_range": (1e-7, 1.0),
        "xlabel": "r",
        "ylabel": "φ(r)",
        "adjoint": "(1/r²) d/dr(r² dλ/dr) = source(residual),  "
                   "λ(A) = 0,  dλ/dr(a) = 0",
    },
    "Density Model": {
        "params": [
            ("A", 2.0, 1.0, 1.0, 1.0, 0.0, 100.0, 0.0, 100.0, 4, 0.1),
            ("r0", 0.05, 0.05, 0.05, 0.01, 0.0, 0.1, 0.0, 0.1, 5, 0.001),
            ("σ", 0.02, 0.02, 0.02, 0.005, 0.0001, 0.1, 0.0001, 0.1, 5, 0.001),
        ],
        "noise_range": (1e-8, 1.0),
        "xlabel": "r",
        "ylabel": "φ(r)",
        "adjoint": "(1/r²) d/dr(r² dλ/dr) = source(residual),  "
                   "λ(A) = 0,  dλ/dr(a) = 0",
    },
}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Bayesian Adjoint-based Optimization — Visual Inference Lab")
        self.resize(1620, 1000)
        self.setMinimumSize(1280, 740)
        self.setStyleSheet(DARK_QSS)

        self.model_type = "1D Poisson"
        self.problem = None
        self.state = None
        self.comparison_results = None
        self.comparison_problems = None
        self._param_rows = []      # list of dicts with label + spin boxes
        self._row_widgets = []     # every widget in a parameter row (for hiding)
        self._busy = False
        self._data_time = None

        self._build_ui()

        self.statusBar().showMessage("Ready")
        # Trigger initial configuration + automatic data generation so that
        # the very first thing the user sees is a real simulation.
        self._on_model_changed(self.model_combo.currentText())

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)

        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        left_scroll.setMinimumWidth(460)
        left_scroll.setMaximumWidth(485)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        control_panel = self._build_control_panel()
        left_scroll.setWidget(control_panel)

        right_panel = self._build_tabs()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([470, 1150])
        root.addWidget(splitter)

    def _build_control_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(8)

        # --- Model selection ------------------------------------------
        model_group = QGroupBox("Model Selection")
        model_layout = QVBoxLayout(model_group)
        self.model_combo = QComboBox()
        self.model_combo.addItems(list(MODEL_SPECS.keys()))
        self.model_combo.currentTextChanged.connect(self._on_model_changed)
        self.model_combo.setToolTip(
            "Select the forward PDE model.  Switching regenerates data at the "
            "displayed true parameters and resets inference results."
        )
        model_layout.addWidget(QLabel("ODE / PDE forward model:"))
        model_layout.addWidget(self.model_combo)
        layout.addWidget(model_group)

        # --- Parameters: true / init / prior --------------------------
        params_group = QGroupBox("True Values, Initial Guess & Prior")
        params_layout = QVBoxLayout(params_group)

        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        headers = ["Param", "True", "Init", "Prior μ", "Prior σ"]
        for col, text in enumerate(headers):
            lab = QLabel(text)
            lab.setStyleSheet(f"color: {MUTED}; font-weight: bold;")
            grid.addWidget(lab, 0, col)

        for row in range(3):
            name_lab = QLabel("—")
            name_lab.setStyleSheet(f"color: {TEXT}; font-weight: bold;")
            grid.addWidget(name_lab, row + 1, 0)

            spins = {}
            row_widgets = [name_lab]
            for col, key in enumerate(["true", "init", "mean", "std"], start=1):
                sp = QDoubleSpinBox()
                sp.setAlignment(Qt.AlignmentFlag.AlignRight)
                sp.setKeyboardTracking(False)
                sp.setMinimumWidth(74)
                sp.setToolTip({
                    "true": "Ground-truth parameter used only to synthesize "
                            "noisy observations.",
                    "init": "Starting point for L-BFGS-B optimization.",
                    "mean": "Prior mean μ₀ of the Gaussian prior.",
                    "std": "Prior standard deviation σ₀ (diagonal prior "
                           "covariance); also used to scale optimization.",
                }[key])
                grid.addWidget(sp, row + 1, col)
                spins[key] = sp
                row_widgets.append(sp)
            spins["label"] = name_lab
            self._param_rows.append(spins)
            self._row_widgets.append(row_widgets)

        grid.setColumnStretch(0, 0)
        for c in range(1, 5):
            grid.setColumnStretch(c, 1)
        params_layout.addLayout(grid)

        snr_row = QHBoxLayout()
        snr_row.addWidget(QLabel("Signal-to-noise ratio (SNR):"))
        self.snr_spin = QDoubleSpinBox()
        self.snr_spin.setRange(2.0, 1.0e6)
        self.snr_spin.setDecimals(1)
        self.snr_spin.setValue(100.0)
        self.snr_spin.setSingleStep(10.0)
        self.snr_spin.setToolTip(
            "Noise σ = RMS(signal) / SNR.  Larger SNR = cleaner data."
        )
        snr_row.addWidget(self.snr_spin)
        params_layout.addLayout(snr_row)

        hint = QLabel("Observation noise is generated as σ = RMS(noisy-free signal) / SNR.")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {MUTED}; font-size: 11px;")
        params_layout.addWidget(hint)
        layout.addWidget(params_group)

        # --- Action buttons -------------------------------------------
        actions_group = QGroupBox("Workflow")
        actions_layout = QVBoxLayout(actions_group)
        actions_layout.setSpacing(6)

        self.generate_btn = QPushButton("1. Generate Data")
        self.generate_btn.clicked.connect(self.generate_data)
        self.generate_btn.setToolTip(
            "Synthesize noisy observations from the current true parameters "
            "and SNR, then reset inference results."
        )
        actions_layout.addWidget(self.generate_btn)

        self.optimize_btn = QPushButton("2. Run BFGS Optimization")
        self.optimize_btn.clicked.connect(self.run_optimization)
        self.optimize_btn.setToolTip(
            "Find the MAP with scaled L-BFGS-B using adjoint gradients; also "
            "computes the Hessian, objective slices and adjoint field."
        )
        actions_layout.addWidget(self.optimize_btn)

        self.pca_btn = QPushButton("3. Run PCA Posterior Sampling")
        self.pca_btn.clicked.connect(self.run_pca)
        self.pca_btn.setToolTip(
            "Laplace approximation: invert the MAP Hessian, then draw Gaussian "
            "samples along its principal components."
        )
        actions_layout.addWidget(self.pca_btn)

        self.mcmc_btn = QPushButton("4. Run MCMC Sampling")
        self.mcmc_btn.clicked.connect(self.run_mcmc)
        self.mcmc_btn.setToolTip(
            "Run Metropolis–Hastings MCMC (1200 retained samples) using the "
            "Laplace covariance as the proposal."
        )
        actions_layout.addWidget(self.mcmc_btn)

        self.full_btn = QPushButton("▶ Run Full Pipeline")
        self.full_btn.clicked.connect(self.run_full_pipeline)
        self.full_btn.setToolTip(
            "Run BFGS optimization, PCA sampling and MCMC in one step, then "
            "refresh all six visualisation tabs."
        )
        self.full_btn.setStyleSheet(
            f"QPushButton {{ background-color: {GREEN}; color: #102010; }}"
            f"QPushButton:hover {{ background-color: #6ee7a0; }}"
        )
        actions_layout.addWidget(self.full_btn)

        self.compare_btn = QPushButton("7. Run Model Comparison")
        self.compare_btn.clicked.connect(self.run_model_comparison)
        self.compare_btn.setToolTip(
            "Fit all candidate models to a common synthetic dataset and rank "
            "them by marginal likelihood (Occam factor included)."
        )
        actions_layout.addWidget(self.compare_btn)

        layout.addWidget(actions_group)

        # --- Results ---------------------------------------------------
        results_group = QGroupBox("Results")
        results_layout = QVBoxLayout(results_group)
        self.results_label = QLabel("No results yet. Generate data to begin.")
        self.results_label.setWordWrap(True)
        self.results_label.setTextFormat(Qt.TextFormat.RichText)
        self.results_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        self.results_label.setMinimumHeight(170)
        self.results_label.setStyleSheet(
            f"background-color: {PLOT_BG}; border: 1px solid {BORDER}; "
            f"border-radius: 4px; padding: 6px;"
        )
        results_layout.addWidget(self.results_label)
        layout.addWidget(results_group)

        layout.addStretch()
        return panel

    def _make_plot(self, title="", xlabel="", ylabel="", legend=False,
                   log_y=False):
        plot = pg.PlotWidget(background=PLOT_BG)
        plot.setMinimumHeight(110)
        plot.showGrid(x=True, y=True, alpha=0.22)
        item = plot.getPlotItem()
        if title:
            item.setTitle(title, color=TEXT, size="10pt")
        if xlabel:
            plot.setLabel("bottom", xlabel, color=TEXT)
        if ylabel:
            plot.setLabel("left", ylabel, color=TEXT)
        # Show actual parameter values on the axes (no hidden ×10^k scaling).
        for axis_name in ("bottom", "left"):
            axis = plot.getAxis(axis_name)
            if hasattr(axis, "enableAutoSIPrefix"):
                axis.enableAutoSIPrefix(False)
        if legend:
            plot.addLegend(
                labelTextColor=TEXT,
                brush=pg.mkBrush(BG),
                pen=pg.mkPen(BORDER),
                labelTextSize="8pt",
            )
        if log_y:
            plot.setLogMode(False, True)
        return plot

    def _build_tabs(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)

        self.tab_widget = QTabWidget()
        self.tab_widget.setDocumentMode(True)

        # ================= Tab 1: Model & Data ========================
        tab1 = QWidget()
        l1 = QVBoxLayout(tab1)
        self.solution_plot = self._make_plot(
            "True simulation and noisy observations", "x", "u(x)", legend=True
        )
        self.data_plot = self._make_plot(
            "Observations at sensor locations", "x", "Observation", legend=True
        )
        l1.addWidget(self.solution_plot, stretch=2)
        l1.addWidget(self.data_plot, stretch=1)
        self.tab_widget.addTab(tab1, "1. Model & Data")

        # ================= Tab 2: Optimization ========================
        tab2 = QWidget()
        l2 = QVBoxLayout(tab2)
        self.objective_history_plot = self._make_plot(
            "Objective −log p(θ|y) vs iteration", "Iteration", "Objective"
        )
        self.grad_history_plot = self._make_plot(
            "Scaled gradient norm vs iteration", "Iteration",
            "‖∇F‖ (prior-scaled)", log_y=True
        )
        self.param_history_plot = self._make_plot(
            "Parameter convergence (0 = initial guess, 1 = MAP)", "Iteration",
            "Progress toward MAP", legend=True
        )
        l2.addWidget(self.objective_history_plot, stretch=1)
        l2.addWidget(self.grad_history_plot, stretch=1)
        l2.addWidget(self.param_history_plot, stretch=1)
        self.tab_widget.addTab(tab2, "2. Optimization")

        # ================= Tab 3: PCA Posterior =======================
        tab3 = QWidget()
        l3 = QVBoxLayout(tab3)

        self.pca_scatter_container = QWidget()
        scatter_layout = QHBoxLayout(self.pca_scatter_container)
        scatter_layout.setContentsMargins(0, 0, 0, 0)
        scatter_layout.setSpacing(4)
        self.pca_scatter_plots = []
        for _ in range(3):
            p = self._make_plot("PCA posterior samples", "parameter", "parameter",
                                legend=True)
            scatter_layout.addWidget(p, stretch=1)
            self.pca_scatter_plots.append(p)

        self.pca_hist_container = QWidget()
        hist_layout = QHBoxLayout(self.pca_hist_container)
        hist_layout.setContentsMargins(0, 0, 0, 0)
        hist_layout.setSpacing(4)
        self.pca_hist_plots = []
        for _ in range(3):
            p = self._make_plot("PCA marginal posterior", "parameter", "Count")
            hist_layout.addWidget(p, stretch=1)
            self.pca_hist_plots.append(p)

        l3.addWidget(self.pca_scatter_container, stretch=2)
        l3.addWidget(self.pca_hist_container, stretch=1)
        self.tab_widget.addTab(tab3, "3. PCA Posterior")

        # ================= Tab 4: MCMC ================================
        tab4 = QWidget()
        l4 = QVBoxLayout(tab4)
        self.mcmc_info_label = QLabel("No MCMC samples yet.")
        self.mcmc_info_label.setStyleSheet(f"color: {MUTED};")
        l4.addWidget(self.mcmc_info_label)

        self.mcmc_columns_container = QWidget()
        mcmc_cols_layout = QHBoxLayout(self.mcmc_columns_container)
        mcmc_cols_layout.setContentsMargins(0, 0, 0, 0)
        mcmc_cols_layout.setSpacing(4)
        self.mcmc_trace_plots = []
        self.mcmc_hist_plots = []
        self.mcmc_columns = []
        for _ in range(3):
            col_widget = QWidget()
            col_layout = QVBoxLayout(col_widget)
            col_layout.setContentsMargins(0, 0, 0, 0)
            col_layout.setSpacing(3)
            trace = self._make_plot("MCMC trace", "Iteration", "Parameter")
            hist = self._make_plot("MCMC posterior", "Parameter", "Count")
            col_layout.addWidget(trace, stretch=2)
            col_layout.addWidget(hist, stretch=1)
            mcmc_cols_layout.addWidget(col_widget, stretch=1)
            self.mcmc_trace_plots.append(trace)
            self.mcmc_hist_plots.append(hist)
            self.mcmc_columns.append(col_widget)
        l4.addWidget(self.mcmc_columns_container)
        self.tab_widget.addTab(tab4, "4. MCMC")

        # ================= Tab 5: Diagnostics =========================
        tab5 = QWidget()
        l5 = QVBoxLayout(tab5)
        diag_top = QHBoxLayout()
        diag_top.addWidget(QLabel("Objective slice parameter:"))
        self.slice_combo = QComboBox()
        self.slice_combo.currentIndexChanged.connect(self._on_slice_index_changed)
        diag_top.addWidget(self.slice_combo)
        diag_top.addStretch()
        l5.addLayout(diag_top)

        self.diag_info_label = QLabel("Run optimization to see Hessian diagnostics.")
        self.diag_info_label.setWordWrap(True)
        self.diag_info_label.setTextFormat(Qt.TextFormat.RichText)
        self.diag_info_label.setStyleSheet(
            f"background-color: {PLOT_BG}; border: 1px solid {BORDER}; "
            f"border-radius: 4px; padding: 5px;"
        )
        l5.addWidget(self.diag_info_label)

        self.slice_plot = self._make_plot(
            "Objective slice around MAP", "Parameter", "Objective"
        )
        self.hessian_plot = self._make_plot(
            "Hessian eigenvalues at MAP", "Index", "Eigenvalue", log_y=True
        )
        l5.addWidget(self.slice_plot, stretch=2)
        l5.addWidget(self.hessian_plot, stretch=1)
        self.tab_widget.addTab(tab5, "5. Diagnostics")

        # ================= Tab 6: Adjoint =============================
        tab6 = QWidget()
        l6 = QVBoxLayout(tab6)
        self.adjoint_info_label = QLabel("Adjoint equation: —")
        self.adjoint_info_label.setWordWrap(True)
        self.adjoint_info_label.setStyleSheet(f"color: {MUTED};")
        l6.addWidget(self.adjoint_info_label)

        self.adjoint_primal_plot = self._make_plot(
            "Primal solution and data at MAP", "x", "u(x)", legend=True
        )
        self.adjoint_residual_plot = self._make_plot(
            "Data residual (model − data) at MAP", "x", "Residual"
        )
        self.adjoint_field_plot = self._make_plot(
            "Adjoint field λ", "x", "λ(x)"
        )
        l6.addWidget(self.adjoint_primal_plot, stretch=1)
        l6.addWidget(self.adjoint_residual_plot, stretch=1)
        l6.addWidget(self.adjoint_field_plot, stretch=1)
        self.tab_widget.addTab(tab6, "6. Adjoint")

        # ================= Tab 7: Model Comparison ===================
        tab7 = QWidget()
        l7 = QVBoxLayout(tab7)

        self.comparison_info_label = QLabel(
            "Run model comparison to rank 1D Poisson, Spherical Poisson and "
            "Density Model on one common dataset."
        )
        self.comparison_info_label.setWordWrap(True)
        self.comparison_info_label.setStyleSheet(f"color: {MUTED};")
        l7.addWidget(self.comparison_info_label)

        self.comparison_fit_plot = self._make_plot(
            "Candidate MAP fits and shared observations", "x", "u(x)", legend=True
        )
        l7.addWidget(self.comparison_fit_plot, stretch=2)

        self.comparison_table = QTableWidget(0, 7)
        self.comparison_table.setHorizontalHeaderLabels([
            "Rank", "Model", "Log ML", "Log BFL", "Log Occam",
            "Posterior prob.", "MAP parameters",
        ])
        self.comparison_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.comparison_table.horizontalHeader().setStretchLastSection(True)
        self.comparison_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.comparison_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.comparison_table.setMinimumHeight(150)
        l7.addWidget(self.comparison_table, stretch=1)

        info_row = QHBoxLayout()
        self.comparison_entropy_label = QLabel("Model posterior entropy: —")
        self.comparison_entropy_label.setStyleSheet(f"color: {MUTED};")
        info_row.addWidget(self.comparison_entropy_label)
        self.comparison_bf_label = QLabel("Bayes factor (top vs 2nd): —")
        self.comparison_bf_label.setStyleSheet(f"color: {MUTED};")
        info_row.addWidget(self.comparison_bf_label)
        info_row.addStretch()
        l7.addLayout(info_row)

        self.comparison_params_label = QLabel("No comparison results yet.")
        self.comparison_params_label.setWordWrap(True)
        self.comparison_params_label.setTextFormat(Qt.TextFormat.RichText)
        self.comparison_params_label.setStyleSheet(
            f"background-color: {PLOT_BG}; border: 1px solid {BORDER}; "
            f"border-radius: 4px; padding: 5px;"
        )
        l7.addWidget(self.comparison_params_label)

        self.tab_widget.addTab(tab7, "7. Model Comparison")

        tab_tips = [
            "Forward simulation (true solution) and noisy sensor data.",
            "Optimizer convergence: objective, scaled gradient norm and "
            "normalized parameter progress toward the MAP.",
            "Laplace/PCA posterior: scatter pairs (for ≥2 parameters) and "
            "marginal histograms; green = truth, red = MAP.",
            "Metropolis–Hastings MCMC traces and marginal posteriors with "
            "acceptance rate.",
            "Objective slice around the MAP and Hessian eigenvalues "
            "(Laplace uncertainty quantification).",
            "Primal fit at MAP, data residual and adjoint sensitivity field.",
            "Bayesian model comparison: ranked marginal likelihoods, Occam "
            "factors, MAP parameters and information-theory observables.",
        ]
        for idx, tip in enumerate(tab_tips):
            self.tab_widget.setTabToolTip(idx, tip)

        layout.addWidget(self.tab_widget)
        return panel

    # ------------------------------------------------------------------
    # Model configuration
    # ------------------------------------------------------------------
    def _on_model_changed(self, model_type):
        if model_type not in MODEL_SPECS:
            return
        self.model_type = model_type
        spec = MODEL_SPECS[model_type]
        params = spec["params"]
        n = len(params)

        # Hide all rows first, then configure/show active ones
        for row in range(3):
            for w in self._row_widgets[row]:
                w.setVisible(row < n)

        for i, p in enumerate(params):
            (name, true_v, init_v, mean_v, std_v,
             tmin, tmax, imin, imax, dec, step) = p
            row = self._param_rows[i]
            row["label"].setText(name)

            row["true"].setDecimals(dec)
            row["true"].setRange(tmin, tmax)
            row["true"].setSingleStep(step)
            row["true"].setValue(true_v)

            row["init"].setDecimals(dec)
            row["init"].setRange(imin, imax)
            row["init"].setSingleStep(step)
            row["init"].setValue(init_v)

            row["mean"].setDecimals(dec)
            row["mean"].setRange(tmin, tmax)
            row["mean"].setSingleStep(step)
            row["mean"].setValue(mean_v)

            row["std"].setDecimals(max(dec, 5))
            row["std"].setRange(1e-6, 1000.0)
            row["std"].setSingleStep(step)
            row["std"].setValue(std_v)

        # Slice parameter selector
        self.slice_combo.blockSignals(True)
        self.slice_combo.clear()
        for p in params:
            self.slice_combo.addItem(p[0])
        self.slice_combo.setCurrentIndex(0)
        self.slice_combo.blockSignals(False)

        self.adjoint_info_label.setText(
            f"Adjoint equation ({model_type}): {spec['adjoint']}"
        )

        # Reset all inference results and generate fresh data
        self._reset_results()
        self.generate_data()

    # ------------------------------------------------------------------
    # Helpers for reading UI values
    # ------------------------------------------------------------------
    def _active_row_count(self):
        return len(MODEL_SPECS[self.model_type]["params"])

    def _read_params(self, kind):
        n = self._active_row_count()
        return np.array([self._param_rows[i][kind].value() for i in range(n)],
                        dtype=float)

    def _refresh_action_buttons(self):
        has_problem = self.problem is not None
        has_state = self.state is not None
        idle = not self._busy
        self.generate_btn.setEnabled(has_problem and idle)
        self.optimize_btn.setEnabled(has_problem and idle)
        self.pca_btn.setEnabled(has_state and idle)
        self.mcmc_btn.setEnabled(has_state and idle)
        self.full_btn.setEnabled(has_problem and idle)
        self.compare_btn.setEnabled(idle)

    def _set_busy(self, busy=True, message="Working..."):
        """Disable controls and repaint status before running heavy work."""
        self._busy = bool(busy)
        if busy:
            self.statusBar().showMessage(message)
        self._refresh_action_buttons()
        if busy:
            app = QApplication.instance()
            if app is not None:
                app.processEvents()

    # ------------------------------------------------------------------
    # Data generation
    # ------------------------------------------------------------------
    def generate_data(self):
        t_start = time.perf_counter()
        self._data_time = None
        try:
            self._set_busy(True, "Generating synthetic data...")
            spec = MODEL_SPECS[self.model_type]
            true_params = self._read_params("true")
            snr = float(self.snr_spin.value())

            if self.model_type == "Density Model":
                prob = make_problem(
                    self.model_type,
                    true_param=float(true_params[0]),
                    snr=snr,
                    r0=float(true_params[1]),
                    sigma=float(true_params[2]),
                )
            else:
                prob = make_problem(
                    self.model_type,
                    true_param=float(true_params[0]),
                    snr=snr,
                )

            self.problem = prob
            self.state = None
            self._data_time = time.perf_counter() - t_start

            self._clear_result_tabs()
            self._update_model_data_plots()
            self._update_adjoint_plots()
            self._update_results_label()
            self.tab_widget.setCurrentIndex(0)
            self.statusBar().showMessage(
                f"{self.model_type}: generated {len(prob.noisy_data)} observations "
                f"(noise σ = {prob.noise_sigma:.3e}, SNR = {snr:g}; "
                f"{self._data_time*1e3:.1f} ms)"
            )
        except Exception as exc:  # pragma: no cover - defensive GUI guard
            traceback.print_exc()
            self.statusBar().showMessage(f"Data generation failed: {exc}")
            self.results_label.setText(f"<b>Data generation failed:</b><br>{exc}")
        finally:
            self._set_busy(False)

    # ------------------------------------------------------------------
    # Inference actions
    # ------------------------------------------------------------------
    def _run_optimization_core(self):
        if self.problem is None:
            self.generate_data()
        init_params = self._read_params("init")
        prior_mean = self._read_params("mean")
        prior_std = self._read_params("std")
        return optimize_problem(
            self.problem,
            init_params=init_params,
            prior_mean=prior_mean,
            prior_std=prior_std,
            max_iterations=200,
            tolerance=1e-6,
        )

    def run_optimization(self):
        try:
            self._set_busy(True, "Running BFGS optimization (adjoint gradients)...")
            state = self._run_optimization_core()
            self.state = state
            self._update_model_data_plots()
            self._update_optimization_tab()
            self._update_diagnostics_tab()
            self._update_adjoint_plots()
            self._update_results_label()

            p = state["params_map"]
            elapsed_ms = state.get("timings", {}).get(
                "optimization", 0.0
            ) * 1e3
            self.statusBar().showMessage(
                f"Optimization {'converged' if state['converged'] else 'stopped'} "
                f"in {state['iterations']} iterations ({elapsed_ms:.1f} ms); MAP = "
                + ", ".join(f"{n}={v:.5g}" for n, v in
                            zip(self.problem.param_names, p))
            )
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            self.state = None
            self.statusBar().showMessage(f"Optimization failed: {exc}")
            self.results_label.setText(f"<b>Optimization failed:</b><br>{exc}")
        finally:
            self._set_busy(False)

    def run_pca(self):
        if self.state is None:
            self.statusBar().showMessage("Run BFGS optimization first.")
            return
        try:
            self._set_busy(True, "Drawing Laplace/PCA posterior samples...")
            run_pca_sampling(self.state, n_samples=300)
            self._update_pca_tab()
            self._update_results_label()
            self.tab_widget.setCurrentIndex(2)
            elapsed_ms = self.state.get("timings", {}).get("pca", 0.0) * 1e3
            self.statusBar().showMessage(
                f"PCA posterior sampling complete "
                f"({len(self.state['pca_samples'])} samples, {elapsed_ms:.1f} ms)"
            )
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            self.statusBar().showMessage(f"PCA sampling failed: {exc}")
        finally:
            self._set_busy(False)

    def run_mcmc(self):
        if self.state is None:
            self.statusBar().showMessage("Run BFGS optimization first.")
            return
        try:
            self._set_busy(True, "Running Metropolis–Hastings MCMC...")
            run_mcmc_sampling(self.state, n_samples=1200, burn_in=200)
            self._update_mcmc_tab()
            self._update_results_label()
            self.tab_widget.setCurrentIndex(3)
            elapsed_ms = self.state.get("timings", {}).get("mcmc", 0.0) * 1e3
            self.statusBar().showMessage(
                f"MCMC complete: acceptance rate "
                f"{self.state['mcmc_acceptance']:.1%} ({elapsed_ms:.1f} ms)"
            )
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            self.statusBar().showMessage(f"MCMC sampling failed: {exc}")
        finally:
            self._set_busy(False)

    def run_full_pipeline(self):
        if self.problem is None:
            self.generate_data()
        try:
            self._set_busy(True, "Running BFGS → PCA → MCMC...")
            init_params = self._read_params("init")
            prior_mean = self._read_params("mean")
            prior_std = self._read_params("std")
            state = run_inference(
                self.problem,
                init_params=init_params,
                prior_mean=prior_mean,
                prior_std=prior_std,
                n_pca_samples=300,
                n_mcmc_samples=1200,
                n_mcmc_burn=200,
                max_iterations=200,
                tolerance=1e-6,
            )
            self.state = state

            self._update_model_data_plots()
            self._update_optimization_tab()
            self._update_pca_tab()
            self._update_mcmc_tab()
            self._update_diagnostics_tab()
            self._update_adjoint_plots()
            self._update_results_label()
            self.tab_widget.setCurrentIndex(1)
            elapsed_ms = state.get("timings", {}).get("full", 0.0) * 1e3
            self.statusBar().showMessage(
                f"Full pipeline complete: BFGS → PCA sampling → MCMC "
                f"({elapsed_ms:.1f} ms compute)"
            )
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            self.statusBar().showMessage(f"Full pipeline failed: {exc}")
        finally:
            self._set_busy(False)

    def run_model_comparison(self):
        try:
            self._set_busy(True, "Running Bayesian model comparison...")
            true_params = self._read_params("true")
            prior_mean = self._read_params("mean")
            prior_std = self._read_params("std")
            init_params = self._read_params("init")
            snr = float(self.snr_spin.value())
            n_obs = (len(self.problem.noisy_data)
                     if self.problem is not None else 20)
            n_space = (self.problem.n_space if self.problem is not None else 100)
            seed = getattr(self.problem, "seed", 42) if self.problem is not None else 42

            if self.model_type == "Density Model":
                true_param = float(true_params[0])
                r0 = float(true_params[1])
                sigma = float(true_params[2])
            else:
                true_param = float(true_params[0])
                r0 = 0.05
                sigma = 0.02

            problems = make_comparison_problems(
                self.model_type,
                true_param=true_param,
                candidate_models=list(MODEL_SPECS.keys()),
                snr=snr,
                n_obs=n_obs,
                n_space=n_space,
                r0=r0,
                sigma=sigma,
                seed=seed,
            )
            priors = {
                self.model_type: {
                    "mean": prior_mean,
                    "std": prior_std,
                    "init": init_params,
                }
            }
            results = compare_models(
                problems,
                priors=priors,
                max_iterations=200,
                tolerance=1e-6,
            )

            self.comparison_problems = problems
            self.comparison_results = results

            self._update_comparison_tab()
            self.tab_widget.setCurrentIndex(6)
            top = results[0]
            self.statusBar().showMessage(
                f"Model comparison complete: best model = {top['model']} "
                f"(posterior probability {top['posterior_probability']:.4g})"
            )
        except Exception as exc:  # pragma: no cover
            traceback.print_exc()
            self.comparison_results = None
            self.comparison_problems = None
            self.statusBar().showMessage(
                f"Model comparison failed: {exc}"
            )
            self.comparison_params_label.setText(
                f"<b>Model comparison failed:</b><br>{exc}"
            )
        finally:
            self._set_busy(False)

    def _update_comparison_tab(self):
        results = self.comparison_results
        if not results:
            self.comparison_table.setRowCount(0)
            self.comparison_fit_plot.clear()
            self.comparison_info_label.setText(
                "No comparison results yet."
            )
            self.comparison_entropy_label.setText(
                "Model posterior entropy: —"
            )
            self.comparison_bf_label.setText(
                "Bayes factor (top vs 2nd): —"
            )
            self.comparison_params_label.setText("No comparison results yet.")
            return

        problems = self.comparison_problems or {}
        first_problem = next(iter(problems.values())) if problems else None

        # Candidate MAP fits on the shared comparison grid.
        self.comparison_fit_plot.clear()
        if first_problem is not None:
            self.comparison_fit_plot.plot(
                first_problem.x_obs, first_problem.noisy_data,
                pen=None, symbol="o", symbolSize=7,
                symbolBrush=_brush(RED, 210),
                symbolPen=_pen(pg.mkColor(RED).darker(130), 1),
                name="Shared noisy data",
            )
        colors = PALETTE
        for k, result in enumerate(results):
            problem = result["state"]["problem"]
            x = problem.x_grid
            y = problem.solve(result["params_map"])
            color = colors[k % len(colors)]
            self.comparison_fit_plot.plot(
                x, y, pen=_pen(color, 2.0),
                name=f"{result['model']} MAP",
            )
        if first_problem is not None:
            self.comparison_fit_plot.setLabel("bottom", "x", color=TEXT)
            self.comparison_fit_plot.setLabel("left", "u(x)", color=TEXT)
            self.comparison_fit_plot.getPlotItem().setTitle(
                "Candidate MAP fits and shared observations",
                color=TEXT, size="10pt",
            )
            self.comparison_fit_plot.autoRange()

        # Ranked table.
        self.comparison_table.setRowCount(0)
        for result in results:
            row = self.comparison_table.rowCount()
            self.comparison_table.insertRow(row)
            params_txt = ", ".join(
                f"{v:.5g}" for v in result["params_map"]
            )
            values = [
                str(result["rank"]),
                result["model"],
                f"{result['log_marginal_likelihood']:.6g}",
                f"{result['log_best_fit_likelihood']:.6g}",
                f"{result['log_occam_factor']:.6g}",
                f"{result['posterior_probability']:.6g}",
                params_txt,
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 0 or col in (2, 3, 4, 5):
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight
                        | Qt.AlignmentFlag.AlignVCenter
                    )
                self.comparison_table.setItem(row, col, item)

        probs = np.asarray(
            [r["posterior_probability"] for r in results], dtype=float
        )
        prior_probs = np.asarray(
            [r["prior_probability"] for r in results], dtype=float
        )
        post_entropy = float(
            -np.sum(probs[probs > 0] * np.log(probs[probs > 0]))
        )
        prior_entropy = float(
            -np.sum(prior_probs[prior_probs > 0]
                    * np.log(prior_probs[prior_probs > 0]))
        )
        info_gain = prior_entropy - post_entropy
        eff_models = float(np.exp(post_entropy))

        self.comparison_entropy_label.setText(
            f"Model posterior entropy: {post_entropy:.4g} nats; "
            f"effective models: {eff_models:.4g}; "
            f"information gain: {info_gain:.4g} nats"
        )

        if len(results) >= 2:
            log_bf = (
                results[0]["log_marginal_likelihood"]
                - results[1]["log_marginal_likelihood"]
            )
            if log_bf < 700.0:
                bf_txt = f"{np.exp(log_bf):.4g}"
            else:
                bf_txt = f"10^{log_bf / np.log(10):.2f}"
            self.comparison_bf_label.setText(
                f"Bayes factor (top vs. 2nd): {bf_txt} "
                f"(log BF = {log_bf:.4g})"
            )
        else:
            self.comparison_bf_label.setText("Bayes factor (top vs 2nd): —")

        html = [
            f"<b>Best model:</b> {results[0]['model']} "
            f"(posterior probability "
            f"{results[0]['posterior_probability']:.4g})",
        ]
        for result in results:
            state = result["state"]
            params = result["params_map"]
            try:
                hess = np.asarray(state["hessian"], dtype=float)
                hess = 0.5 * (hess + hess.T)
                cov = np.linalg.inv(hess)
                stds = np.sqrt(np.maximum(np.diag(cov), 0.0))
            except (np.linalg.LinAlgError, ValueError):
                stds = np.full(len(params), np.nan)
            param_txt = ", ".join(
                f"{name}={value:.5g}±{std:.3g}"
                for name, value, std in zip(
                    state["problem"].param_names, params, stds
                )
            )
            html.append(
                f"<b>{result['model']}:</b> {param_txt}; "
                f"{'converged' if state['converged'] else 'not converged'} "
                f"in {state['iterations']} iterations; "
                f"acceptance n/a (optimization only)"
            )
        if first_problem is not None:
            html.append(
                f"<b>Shared data:</b> common grid with "
                f"{len(first_problem.noisy_data)} observations, "
                f"noise σ = {first_problem.noise_sigma:.3e}"
            )
        self.comparison_params_label.setText("<br>".join(html))

    # ------------------------------------------------------------------
    # Reset / clearing
    # ------------------------------------------------------------------
    def _reset_results(self):
        self.state = None
        self._data_time = None
        self._refresh_action_buttons()
        self._clear_result_tabs()

    def _clear_plot(self, plot):
        plot.clear()

    def _clear_result_tabs(self):
        for p in [self.solution_plot, self.data_plot,
                  self.objective_history_plot, self.grad_history_plot,
                  self.param_history_plot,
                  self.slice_plot, self.hessian_plot,
                  self.adjoint_primal_plot, self.adjoint_residual_plot,
                  self.adjoint_field_plot]:
            self._clear_plot(p)
        for p in self.pca_scatter_plots + self.pca_hist_plots:
            self._clear_plot(p)
        for p in self.mcmc_trace_plots + self.mcmc_hist_plots:
            self._clear_plot(p)

        self.pca_scatter_container.setVisible(False)
        self.pca_hist_container.setVisible(False)
        self.mcmc_columns_container.setVisible(False)
        self.mcmc_info_label.setText("No MCMC samples yet.")
        self.diag_info_label.setText("Run optimization to see Hessian diagnostics.")
        self.diag_info_label.setStyleSheet(
            f"background-color: {PLOT_BG}; border: 1px solid {BORDER}; "
            f"border-radius: 4px; padding: 5px;"
        )

    # ------------------------------------------------------------------
    # Plot updates
    # ------------------------------------------------------------------
    def _plot_model_fit(self, plot, xlabel, ylabel, title):
        plot.clear()
        prob = self.problem
        if prob is None:
            return
        x = prob.x_grid

        plot.plot(
            x, prob.true_solution,
            pen=_pen(GREEN, 2.5),
            name="True solution",
        )

        if self.state is not None:
            plot.plot(
                x, self.state["map_solution"],
                pen=_pen(BLUE, 2.0, Qt.PenStyle.DashLine),
                name="MAP solution",
            )

        plot.plot(
            prob.x_obs, prob.noisy_data,
            pen=None, symbol="o", symbolSize=7,
            symbolBrush=_brush(RED, 220), symbolPen=_pen(pg.mkColor(RED).darker(130), 1),
            name="Noisy data",
        )

        plot.setLabel("bottom", xlabel, color=TEXT)
        plot.setLabel("left", ylabel, color=TEXT)
        plot.getPlotItem().setTitle(title, color=TEXT, size="10pt")
        plot.autoRange()

    def _plot_observations(self, plot, xlabel, title):
        plot.clear()
        prob = self.problem
        if prob is None:
            return
        obs_true = prob.observe(prob.true_solution)

        plot.plot(
            prob.x_obs, obs_true,
            pen=None, symbol="d", symbolSize=8,
            symbolBrush=_brush(GREEN, 200), symbolPen=_pen(GREEN, 1),
            name="True observations",
        )
        plot.plot(
            prob.x_obs, prob.noisy_data,
            pen=None, symbol="o", symbolSize=7,
            symbolBrush=_brush(RED, 210), symbolPen=_pen(pg.mkColor(RED).darker(130), 1),
            name="Noisy data",
        )
        if self.state is not None:
            plot.plot(
                prob.x_obs, self.state["map_obs"],
                pen=None, symbol="x", symbolSize=8,
                symbolBrush=None, symbolPen=_pen(CYAN, 2),
                name="MAP predictions",
            )

        plot.setLabel("bottom", xlabel, color=TEXT)
        plot.setLabel("left", "Observation", color=TEXT)
        plot.getPlotItem().setTitle(title, color=TEXT, size="10pt")
        plot.autoRange()

    def _update_model_data_plots(self):
        spec = MODEL_SPECS[self.model_type]
        self._plot_model_fit(
            self.solution_plot,
            spec["xlabel"], spec["ylabel"],
            f"True simulation and observations — {self.model_type}",
        )
        self._plot_observations(
            self.data_plot,
            spec["xlabel"],
            f"Observations at sensor locations — {self.model_type}",
        )

    def _update_optimization_tab(self):
        state = self.state
        if state is None or self.problem is None:
            return
        obj_hist = np.asarray(state["obj_history"], dtype=float)
        grad_hist = np.asarray(state["grad_history"], dtype=float)
        param_hist = np.asarray(state["param_history"], dtype=float)
        n = min(len(obj_hist), len(param_hist), len(grad_hist))

        # Objective history
        self.objective_history_plot.clear()
        it = np.arange(n)
        self.objective_history_plot.plot(
            it, obj_hist[:n],
            pen=_pen(BLUE, 2.0), symbol="o", symbolSize=5,
            symbolBrush=_brush(BLUE), symbolPen=_pen(BLUE),
        )
        self.objective_history_plot.setLabel("bottom", "Iteration", color=TEXT)
        self.objective_history_plot.setLabel("left", "Objective", color=TEXT)
        self.objective_history_plot.getPlotItem().setTitle(
            f"Objective −log p(θ|y) vs iteration "
            f"({'converged' if state['converged'] else 'not converged'} "
            f"in {state['iterations']} iters)",
            color=TEXT, size="10pt",
        )
        self.objective_history_plot.autoRange()

        # Gradient norm (in prior-scaled units, log axis)
        self.grad_history_plot.clear()
        gnorm = np.linalg.norm(grad_hist[:n], axis=1)
        gnorm = np.maximum(gnorm, 1e-16)
        self.grad_history_plot.plot(
            it, gnorm,
            pen=_pen(ORANGE, 2.0), symbol="t", symbolSize=5,
            symbolBrush=_brush(ORANGE), symbolPen=_pen(ORANGE),
        )
        self.grad_history_plot.setLabel("bottom", "Iteration", color=TEXT)
        self.grad_history_plot.setLabel(
            "left", "‖∇F‖ (prior-scaled, log)", color=TEXT
        )
        self.grad_history_plot.getPlotItem().setTitle(
            "Scaled gradient norm vs iteration", color=TEXT, size="10pt"
        )
        self.grad_history_plot.autoRange()

        # Parameter convergence normalized per parameter: 0 = initial guess,
        # 1 = MAP.  This keeps small relative moves (e.g. r0, sigma) visible
        # alongside large amplitudes on a single readable scale.
        self.param_history_plot.clear()
        names = self.problem.param_names
        params_map = np.asarray(state["params_map"], dtype=float)
        for j in range(param_hist.shape[1]):
            init_val = float(param_hist[0, j])
            map_val = float(params_map[j])
            delta = map_val - init_val
            denom = abs(delta) if abs(delta) > 1e-12 * max(
                1.0, abs(init_val), abs(map_val)
            ) else 1.0
            progress = (param_hist[:n, j] - init_val) / denom
            color = PALETTE[j % len(PALETTE)]
            self.param_history_plot.plot(
                it, progress,
                pen=_pen(color, 2.0),
                symbol="o", symbolSize=4,
                symbolBrush=_brush(color),
                name=f"{names[j]}: {init_val:.4g} → {map_val:.4g}",
            )
        self.param_history_plot.addItem(pg.InfiniteLine(
            pos=0.0, angle=0, pen=_pen(MUTED, 1.0)
        ))
        self.param_history_plot.addItem(pg.InfiniteLine(
            pos=1.0, angle=0, pen=_pen(GREEN, 1.5, Qt.PenStyle.DashLine)
        ))
        self.param_history_plot.setLabel("bottom", "Iteration", color=TEXT)
        self.param_history_plot.setLabel(
            "left", "Progress toward MAP (0→1)", color=TEXT
        )
        self.param_history_plot.getPlotItem().setTitle(
            "Parameter convergence (0 = initial guess, 1 = MAP)",
            color=TEXT, size="10pt"
        )
        self.param_history_plot.setYRange(-0.15, 1.2, padding=0.0)
        self.param_history_plot.enableAutoRange(axis="x")

    def _plot_histogram(self, plot, samples, name, title,
                        true_val=None, map_val=None):
        plot.clear()
        vals = np.asarray(samples, dtype=float).ravel()
        if len(vals) == 0:
            return
        vmin, vmax = float(vals.min()), float(vals.max())
        if not np.isfinite(vmin) or not np.isfinite(vmax):
            return
        if vmax <= vmin:
            vmax = vmin + max(1e-9, abs(vmin) * 1e-6)
        counts, edges = np.histogram(vals, bins=30, range=(vmin, vmax))
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = edges[1] - edges[0]
        bars = pg.BarGraphItem(
            x=centers, height=counts, width=width * 0.88,
            brush=_brush(BLUE, 190), pen=_pen(BORDER, 1),
        )
        plot.addItem(bars)
        ymax = max(float(np.max(counts)), 1.0) * 1.15

        if true_val is not None:
            plot.addItem(pg.InfiniteLine(
                pos=float(true_val), angle=90,
                pen=_pen(GREEN, 2, Qt.PenStyle.DashLine),
            ))
        if map_val is not None:
            plot.addItem(pg.InfiniteLine(
                pos=float(map_val), angle=90,
                pen=_pen(RED, 2),
            ))

        plot.setLabel("bottom", name, color=TEXT)
        plot.setLabel("left", "Count", color=TEXT)
        plot.getPlotItem().setTitle(title, color=TEXT, size="9pt")
        plot.setYRange(0, ymax, padding=0)
        plot.autoRange()
        # Keep zero baseline after autoRange
        plot.setYRange(0, ymax, padding=0.02)

    def _plot_scatter(self, plot, samples, i, j, name_i, name_j, title):
        plot.clear()
        prob = self.problem
        state = self.state
        x = samples[:, i]
        y = samples[:, j]
        plot.plot(
            x, y, pen=None, symbol="o", symbolSize=6,
            symbolBrush=_brush(BLUE, 140), symbolPen=None,
            name="PCA samples",
        )
        tx, ty = prob.true_params[i], prob.true_params[j]
        mx, my = state["params_map"][i], state["params_map"][j]
        plot.plot(
            [tx], [ty], pen=None, symbol="star", symbolSize=14,
            symbolBrush=_brush(GREEN, 255), symbolPen=_pen("#0b2a16", 1),
            name="True",
        )
        plot.plot(
            [mx], [my], pen=None, symbol="d", symbolSize=11,
            symbolBrush=_brush(RED, 255), symbolPen=_pen("#2a0b0b", 1),
            name="MAP",
        )
        plot.setLabel("bottom", name_i, color=TEXT)
        plot.setLabel("left", name_j, color=TEXT)
        plot.getPlotItem().setTitle(title, color=TEXT, size="9pt")
        plot.autoRange()

    def _update_pca_tab(self):
        state = self.state
        prob = self.problem
        if state is None or prob is None or state.get("pca_samples") is None:
            return
        samples = np.asarray(state["pca_samples"], dtype=float)
        d = samples.shape[1]
        names = prob.param_names
        params_map = state["params_map"]

        # Scatter row for d >= 2
        if d >= 2:
            self.pca_scatter_container.setVisible(True)
            pairs = [(0, 1)] if d == 2 else [(0, 1), (0, 2), (1, 2)]
            for k in range(3):
                if k < len(pairs):
                    i, j = pairs[k]
                    self.pca_scatter_plots[k].setVisible(True)
                    self._plot_scatter(
                        self.pca_scatter_plots[k], samples, i, j,
                        names[i], names[j],
                        f"{names[i]} vs {names[j]} (PCA Laplace samples)",
                    )
                else:
                    self.pca_scatter_plots[k].setVisible(False)
                    self.pca_scatter_plots[k].clear()
        else:
            self.pca_scatter_container.setVisible(False)
            for p in self.pca_scatter_plots:
                p.clear()

        # Marginal histograms for all parameters
        self.pca_hist_container.setVisible(True)
        for i in range(3):
            if i < d:
                self.pca_hist_plots[i].setVisible(True)
                vals = samples[:, i]
                title = (
                    f"{names[i]}: mean={vals.mean():.5g}, "
                    f"std={vals.std():.3g}  (green=true, red=MAP)"
                )
                self._plot_histogram(
                    self.pca_hist_plots[i], vals, names[i], title,
                    true_val=prob.true_params[i],
                    map_val=params_map[i],
                )
            else:
                self.pca_hist_plots[i].setVisible(False)
                self.pca_hist_plots[i].clear()

    def _update_mcmc_tab(self):
        state = self.state
        prob = self.problem
        if state is None or prob is None or state.get("mcmc_samples") is None:
            return
        samples = np.asarray(state["mcmc_samples"], dtype=float)
        names = prob.param_names
        d = samples.shape[1]
        params_map = state["params_map"]
        acc = state.get("mcmc_acceptance")
        acc_txt = f"{acc:.1%}" if acc is not None else "n/a"
        self.mcmc_info_label.setText(
            f"Metropolis-Hastings MCMC — {len(samples)} retained samples, "
            f"acceptance rate = {acc_txt}.  "
            f"(Red dashed = MAP, green dashed = true value)"
        )
        self.mcmc_columns_container.setVisible(True)

        for i in range(3):
            if i < d:
                self.mcmc_columns[i].setVisible(True)
                vals = samples[:, i]
                it = np.arange(len(vals))

                trace = self.mcmc_trace_plots[i]
                trace.clear()
                trace.plot(
                    it, vals,
                    pen=_pen(PALETTE[i % len(PALETTE)], 1),
                )
                trace.addItem(pg.InfiniteLine(
                    pos=float(params_map[i]), angle=0,
                    pen=_pen(RED, 2, Qt.PenStyle.DashLine),
                ))
                trace.addItem(pg.InfiniteLine(
                    pos=float(prob.true_params[i]), angle=0,
                    pen=_pen(GREEN, 2, Qt.PenStyle.DashLine),
                ))
                trace.setLabel("bottom", "Iteration", color=TEXT)
                trace.setLabel("left", names[i], color=TEXT)
                trace.getPlotItem().setTitle(
                    f"{names[i]} trace: mean={vals.mean():.5g}, "
                    f"std={vals.std():.3g}",
                    color=TEXT, size="9pt",
                )
                trace.autoRange()

                hist = self.mcmc_hist_plots[i]
                self._plot_histogram(
                    hist, vals, names[i],
                    f"{names[i]} MCMC posterior (green=true, red=MAP)",
                    true_val=prob.true_params[i],
                    map_val=params_map[i],
                )
            else:
                self.mcmc_columns[i].setVisible(False)
                self.mcmc_trace_plots[i].clear()
                self.mcmc_hist_plots[i].clear()

    def _update_diagnostics_tab(self):
        state = self.state
        prob = self.problem
        if state is None or prob is None:
            return
        H = np.asarray(state["hessian"], dtype=float)
        eigs = np.linalg.eigvalsh(H)
        try:
            invH = np.linalg.inv(H)
            stds = np.sqrt(np.maximum(np.diag(invH), 0.0))
        except np.linalg.LinAlgError:
            stds = np.full(len(state["params_map"]), np.nan)

        names = prob.param_names
        map_txt = ", ".join(
            f"{n}={v:.5g}±{s:.3g}" for n, v, s in
            zip(names, state["params_map"], stds)
        )
        eig_txt = ", ".join(f"{e:.3e}" for e in eigs)
        self.diag_info_label.setText(
            f"<b>MAP (Laplace std):</b> {map_txt}<br>"
            f"<b>Hessian eigenvalues:</b> [{eig_txt}]<br>"
            f"<b>Converged:</b> {state['converged']} in "
            f"{state['iterations']} iterations &nbsp;|&nbsp; "
            f"<b>Objective at MAP:</b> {state['obj_history'][-1]:.6g}"
        )

        # Hessian eigenvalue plot (log axis)
        hp = self.hessian_plot
        hp.clear()
        idx = np.arange(len(eigs))
        safe_eigs = np.maximum(eigs, 1e-16)
        hp.plot(
            idx, safe_eigs,
            pen=_pen(PURPLE, 1.5), symbol="o", symbolSize=8,
            symbolBrush=_brush(PURPLE), symbolPen=_pen(PURPLE),
        )
        hp.getAxis("bottom").setTicks(
            [[(i, str(i)) for i in range(len(eigs))]]
        )
        hp.setLabel("bottom", "Eigenvalue index", color=TEXT)
        hp.setLabel("left", "Eigenvalue (log)", color=TEXT)
        hp.getPlotItem().setTitle(
            "Hessian eigenvalues at MAP (log scale)", color=TEXT, size="10pt"
        )
        hp.setXRange(-0.5, max(0.5, len(eigs) - 0.5), padding=0.05)
        hp.autoRange()
        hp.setXRange(-0.5, max(0.5, len(eigs) - 0.5), padding=0.05)

        self._update_slice_plot(stds)

    def _update_slice_plot(self, stds=None):
        state = self.state
        prob = self.problem
        if state is None or prob is None:
            return
        idx = max(0, int(self.slice_combo.currentIndex()))
        d = len(state["params_map"])
        if idx >= d:
            idx = 0

        H = np.asarray(state["hessian"], dtype=float)
        if stds is None:
            try:
                stds = np.sqrt(np.maximum(np.diag(np.linalg.inv(H)), 0.0))
            except np.linalg.LinAlgError:
                stds = np.full(d, np.nan)

        s = stds[idx] if np.isfinite(stds[idx]) and stds[idx] > 0 else \
            max(abs(state["params_map"][idx]) * 0.1, 0.01)
        span = max(4.0 * s, 1e-6)
        center = float(state["params_map"][idx])
        values, objs = prob.objective_slice(
            state["params_map"], state["objective"],
            index=idx, span=span, n_points=121,
        )

        sp = self.slice_plot
        sp.clear()
        sp.plot(values, objs, pen=_pen(BLUE, 2.2))
        sp.addItem(pg.InfiniteLine(
            pos=center, angle=90, pen=_pen(RED, 2)
        ))
        sp.addItem(pg.InfiniteLine(
            pos=float(prob.true_params[idx]), angle=90,
            pen=_pen(GREEN, 2, Qt.PenStyle.DashLine),
        ))
        name = prob.param_names[idx]
        sp.setLabel("bottom", name, color=TEXT)
        sp.setLabel("left", "Objective −log p(θ|y)", color=TEXT)
        sp.getPlotItem().setTitle(
            f"Objective slice along {name} around MAP "
            f"(±4 Laplace σ; red=MAP, green=true)",
            color=TEXT, size="10pt",
        )
        sp.autoRange()

    def _on_slice_index_changed(self, _index):
        if self.state is None:
            return
        try:
            self._update_slice_plot()
        except Exception:  # pragma: no cover
            traceback.print_exc()

    def _update_adjoint_plots(self):
        spec = MODEL_SPECS[self.model_type]
        self._plot_model_fit(
            self.adjoint_primal_plot,
            spec["xlabel"], spec["ylabel"],
            f"Primal solution and data at MAP — {self.model_type}",
        )
        self.adjoint_residual_plot.clear()
        self.adjoint_field_plot.clear()

        prob = self.problem
        if prob is None:
            return

        self.adjoint_residual_plot.setLabel(
            "bottom", spec["xlabel"], color=TEXT
        )
        self.adjoint_residual_plot.setLabel("left", "Residual", color=TEXT)
        self.adjoint_field_plot.setLabel(
            "bottom", spec["xlabel"], color=TEXT
        )
        self.adjoint_field_plot.setLabel("left", "λ", color=TEXT)

        if self.state is None:
            self.adjoint_residual_plot.getPlotItem().setTitle(
                "Data residual at MAP (run BFGS to compute)",
                color=MUTED, size="10pt",
            )
            self.adjoint_field_plot.getPlotItem().setTitle(
                "Adjoint field λ (run BFGS to compute)",
                color=MUTED, size="10pt",
            )
            return

        state = self.state
        residual = np.asarray(state["residual_obs"], dtype=float)
        lam = np.asarray(state["adjoint_field"], dtype=float)

        # Residual stem-like plot
        rp = self.adjoint_residual_plot
        rp.clear()
        rp.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=_pen(MUTED, 1)))
        xs = prob.x_obs
        if len(xs) > 1:
            width = float(np.min(np.diff(xs))) * 0.6
        else:
            width = 0.01
        bars = pg.BarGraphItem(
            x=xs, height=residual, width=width,
            brush=_brush(ORANGE, 180), pen=_pen(ORANGE, 1),
        )
        rp.addItem(bars)
        rp.setLabel("bottom", spec["xlabel"], color=TEXT)
        rp.setLabel("left", "Residual (model − data)", color=TEXT)
        rp.getPlotItem().setTitle(
            f"Data residual at MAP — max |r| = "
            f"{np.max(np.abs(residual)):.3e}",
            color=TEXT, size="10pt",
        )
        rp.autoRange()

        # Adjoint field
        ap = self.adjoint_field_plot
        ap.clear()
        ap.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=_pen(MUTED, 1)))
        ap.plot(
            prob.x_grid, lam,
            pen=_pen(PURPLE, 2.5),
            fillLevel=0.0, brush=_brush(PURPLE, 70),
        )
        ap.setLabel("bottom", spec["xlabel"], color=TEXT)
        ap.setLabel("left", "Adjoint field λ", color=TEXT)
        ap.getPlotItem().setTitle(
            f"Adjoint field λ at MAP — range "
            f"[{lam.min():.3e}, {lam.max():.3e}]",
            color=TEXT, size="10pt",
        )
        ap.autoRange()

    # ------------------------------------------------------------------
    # Results summary
    # ------------------------------------------------------------------
    def _update_results_label(self):
        prob = self.problem
        if prob is None:
            self.results_label.setText("No results yet.")
            return

        names = prob.param_names
        true_txt = ", ".join(
            f"{n}={v:.5g}" for n, v in zip(names, prob.true_params)
        )
        html = [
            f"<b>Model:</b> {self.model_type}",
            f"<b>Noise σ:</b> {prob.noise_sigma:.3e} &nbsp; "
            f"<b>Signal RMS:</b> {prob.signal_rms:.3e}",
            f"<b>True parameters:</b> {true_txt}",
        ]

        state = self.state
        if state is not None:
            map_txt = ", ".join(
                f"{n}={v:.5g}" for n, v in
                zip(names, state["params_map"])
            )
            conv_color = GREEN if state["converged"] else ORANGE
            html.append(
                f"<b>MAP:</b> {map_txt}<br>"
                f"<span style='color:{conv_color}'><b>"
                f"{'Converged' if state['converged'] else 'Not converged'}</b>"
                f"</span> in {state['iterations']} iterations "
                f"({state['opt_result'].get('method', 'BFGS')})"
            )
            html.append(
                f"<b>Objective at MAP:</b> {state['obj_history'][-1]:.6g}"
            )

            if state.get("pca_samples") is not None:
                s = np.asarray(state["pca_samples"])
                pca_txt = ", ".join(
                    f"{n}={m:.4g}±{sd:.3g}" for n, m, sd in
                    zip(names, s.mean(axis=0), s.std(axis=0))
                )
                html.append(f"<b>PCA posterior:</b> {pca_txt}")
            if state.get("mcmc_samples") is not None:
                s = np.asarray(state["mcmc_samples"])
                mcmc_txt = ", ".join(
                    f"{n}={m:.4g}±{sd:.3g}" for n, m, sd in
                    zip(names, s.mean(axis=0), s.std(axis=0))
                )
                acc = state.get("mcmc_acceptance")
                acc_txt = f"{acc:.1%}" if acc is not None else "n/a"
                html.append(
                    f"<b>MCMC posterior:</b> {mcmc_txt} "
                    f"(acceptance {acc_txt})"
                )

        timing_parts = []
        if self._data_time is not None:
            timing_parts.append(f"data {self._data_time * 1e3:.1f} ms")
        if state is not None:
            timings = state.get("timings", {})
            for key, label in (("optimization", "optimization"),
                               ("pca", "PCA"), ("mcmc", "MCMC"),
                               ("full", "full pipeline")):
                if key in timings:
                    timing_parts.append(f"{label} {timings[key] * 1e3:.1f} ms")
        if timing_parts:
            html.append("<b>Timings:</b> " + " · ".join(timing_parts))

        self.results_label.setText("<br>".join(html))


def main():
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    app.setApplicationName("Bayesian Inference")
    app.setApplicationDisplayName("Bayesian Adjoint-based Optimization")
    font = QFont()
    font.setPointSize(10)
    app.setFont(font)
    apply_app_theme(app)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
