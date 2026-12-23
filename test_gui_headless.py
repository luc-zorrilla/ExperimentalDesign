#!/usr/bin/env python3
"""Headless functional test for the Bayesian Inference GUI.

Runs with the Qt ``offscreen`` platform so it also works on servers/CI.
For every model (1D Poisson, Spherical Poisson, Density Model) it:

* instantiates and shows the real MainWindow,
* verifies that the simulated data and curves are actually plotted
  (and that a grabbed frame contains non-background content),
* clicks through Generate Data -> BFGS -> PCA -> MCMC,
* checks that the MAP is close to the true parameters, that PCA/MCMC
  samples are consistent with the MAP, and that all six plots are populated,
* exercises the Full Pipeline button and grabs every tab.

Exit code 0 means every check passed.
"""

import os
import sys
import tempfile

# Must be set before importing PySide6
if not os.environ.get("QT_QPA_PLATFORM"):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np

from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QImage

import pyqtgraph as pg

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from live_gui.main_window import MainWindow, MODEL_SPECS  # noqa: E402
from live_gui.theme import apply_app_theme  # noqa: E402


# ---------------------------------------------------------------------------
# Small inspection helpers
# ---------------------------------------------------------------------------

def process(app, n=3):
    for _ in range(n):
        app.processEvents()


def data_items(plot):
    return plot.getPlotItem().listDataItems()


def bar_items(plot):
    return [it for it in plot.getPlotItem().items
            if isinstance(it, pg.BarGraphItem)]


def line_items(plot):
    return [it for it in plot.getPlotItem().items
            if isinstance(it, pg.InfiniteLine)]


def unique_colors(qimage):
    """Count distinct sampled pixel colours to prove the frame is not blank."""
    img = qimage.convertToFormat(QImage.Format.Format_RGB32)
    colors = set()
    step = max(1, min(img.width(), img.height()) // 120)
    for y in range(0, img.height(), step):
        for x in range(0, img.width(), step):
            colors.add(img.pixel(x, y))
    return len(colors)


def grab_ok(window):
    pix = window.grab()
    assert not pix.isNull(), "window.grab() returned a null pixmap"
    n_colors = unique_colors(pix.toImage())
    assert n_colors > 12, f"rendered frame looks blank ({n_colors} colours)"
    return pix


def assert_curve_has_data(plot, label, min_items=1):
    items = data_items(plot)
    assert len(items) >= min_items, (
        f"{label}: expected >= {min_items} curve items, got {len(items)}"
    )
    for it in items:
        xs, ys = it.getData()
        assert xs is not None and ys is not None, f"{label}: curve has no data"
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        assert len(xs) > 0 and len(ys) > 0, f"{label}: curve is empty"
        assert np.all(np.isfinite(xs)) and np.all(np.isfinite(ys)), (
            f"{label}: curve contains non-finite values"
        )


# ---------------------------------------------------------------------------
# Main test
# ---------------------------------------------------------------------------

def main():
    app = QApplication.instance() or QApplication(sys.argv)
    apply_app_theme(app)

    save_dir = os.environ.get(
        "GUI_TEST_SAVE_DIR", os.path.join(tempfile.gettempdir(),
                                         "bayes_gui_test_shots")
    )
    os.makedirs(save_dir, exist_ok=True)

    win = MainWindow()
    win.resize(1620, 1000)
    win.show()
    process(app, 5)

    # ---- Startup state: a real simulation must already be visible ----
    assert win.isVisible(), "MainWindow is not visible"
    assert win.problem is not None, "No problem generated at startup"
    assert win.tab_widget.count() == 7
    assert win.problem.model_type == "1D Poisson"
    assert len(win.problem.noisy_data) == 20
    assert_curve_has_data(win.solution_plot, "startup solution", 2)
    assert_curve_has_data(win.data_plot, "startup observations", 2)
    grab_ok(win)
    print("[ok] startup: window visible, simulation and data plotted")

    # ---- SNR control actually changes the generated noise ----
    sigma_100 = win.problem.noise_sigma
    win.snr_spin.setValue(50.0)
    win.generate_btn.click()
    process(app)
    assert np.isclose(win.problem.noise_sigma, 2.0 * sigma_100, rtol=0.02), (
        "Lowering SNR from 100 to 50 should double noise sigma"
    )
    win.snr_spin.setValue(100.0)
    win.generate_btn.click()
    process(app)
    assert np.isclose(win.problem.noise_sigma, sigma_100, rtol=1e-6)
    print("[ok] SNR control regenerates noise correctly")

    expected_true = {
        "1D Poisson": (np.array([2.0]), np.array([0.05])),
        "Spherical Poisson": (np.array([1.0]), np.array([0.05])),
        "Density Model": (np.array([2.0, 0.05, 0.02]),
                          np.array([0.10, 0.002, 0.001])),
    }

    for model_type in ["1D Poisson", "Spherical Poisson", "Density Model"]:
        print(f"\n=== {model_type} ===")
        win.model_combo.setCurrentIndex(win.model_combo.findText(model_type))
        process(app, 4)

        prob = win.problem
        assert prob is not None and prob.model_type == model_type
        assert win.state is None, "Switching models should reset inference state"
        true_arr, atol = expected_true[model_type]
        d = len(true_arr)
        assert prob.true_params.shape == (d,)
        assert np.allclose(prob.true_params, true_arr)
        assert_curve_has_data(win.solution_plot, f"{model_type} solution", 2)
        assert_curve_has_data(win.data_plot, f"{model_type} observations", 2)
        assert len(win.problem.noisy_data) == 20
        grab_ok(win)

        # ---- 2. BFGS optimization ----
        assert win.optimize_btn.isEnabled()
        win.optimize_btn.click()
        process(app, 4)
        st = win.state
        assert st is not None, "BFGS produced no state"
        assert st["converged"], f"{model_type}: optimizer did not converge"
        assert np.all(np.isfinite(st["params_map"]))
        assert np.allclose(st["params_map"], true_arr, atol=atol, rtol=0), (
            f"{model_type}: MAP {st['params_map']} not close to true {true_arr}"
        )
        assert_curve_has_data(win.solution_plot,
                              f"{model_type} solution with MAP", 3)
        assert_curve_has_data(win.objective_history_plot,
                              f"{model_type} objective history", 1)
        assert_curve_has_data(win.grad_history_plot,
                              f"{model_type} gradient history", 1)
        assert_curve_has_data(win.param_history_plot,
                              f"{model_type} parameter history", d)

        # Adjoint field must be non-trivial
        lam = np.asarray(st["adjoint_field"], dtype=float)
        assert lam.shape == (prob.n_space,)
        assert np.all(np.isfinite(lam))
        assert np.max(np.abs(lam)) > 1e-15, "Adjoint field is identically zero"
        assert len(bar_items(win.adjoint_residual_plot)) >= 1
        assert_curve_has_data(win.adjoint_primal_plot,
                              f"{model_type} adjoint primal", 3)
        adj_items = data_items(win.adjoint_field_plot)
        assert len(adj_items) >= 1
        assert np.max(np.abs(np.asarray(adj_items[0].getData()[1]))) > 1e-15
        assert "Hessian eigenvalues" in win.diag_info_label.text()
        assert len(bar_items(win.mcmc_hist_plots[0])) == 0

        # Diagnostics: objective slice for every parameter
        for i in range(d):
            win.slice_combo.setCurrentIndex(i)
            process(app)
            assert_curve_has_data(win.slice_plot,
                                  f"{model_type} slice {i}", 1)
        print(f"[ok] BFGS converged in {st['iterations']} iters; "
              f"MAP={np.array2string(st['params_map'], precision=5)}; "
              f"adjoint plotted")

        # ---- 3. PCA posterior sampling ----
        assert win.pca_btn.isEnabled()
        win.pca_btn.click()
        process(app, 4)
        st = win.state
        pcs = np.asarray(st["pca_samples"], dtype=float)
        assert pcs.shape == (300, d), f"Bad PCA shape {pcs.shape}"
        assert np.all(np.isfinite(pcs))
        assert not win.pca_hist_container.isHidden()
        for i in range(d):
            assert not win.pca_hist_plots[i].isHidden()
            assert len(bar_items(win.pca_hist_plots[i])) >= 1
            assert len(line_items(win.pca_hist_plots[i])) >= 2
        if d == 1:
            assert win.pca_scatter_container.isHidden()
        else:
            assert not win.pca_scatter_container.isHidden()
            n_pairs = 1 if d == 2 else 3
            for k in range(n_pairs):
                assert not win.pca_scatter_plots[k].isHidden()
                assert_curve_has_data(
                    win.pca_scatter_plots[k],
                    f"{model_type} PCA scatter {k}", 3
                )
            for k in range(n_pairs, 3):
                assert win.pca_scatter_plots[k].isHidden()
        grab_ok(win)
        print(f"[ok] PCA sampling: {pcs.shape}, histograms/scatter populated")

        # ---- 4. MCMC sampling ----
        assert win.mcmc_btn.isEnabled()
        win.mcmc_btn.click()
        process(app, 4)
        st = win.state
        chain = np.asarray(st["mcmc_samples"], dtype=float)
        assert chain.shape == (1200, d), f"Bad MCMC shape {chain.shape}"
        assert np.all(np.isfinite(chain))
        acc = st["mcmc_acceptance"]
        assert acc is not None and 0.05 < acc < 0.95, (
            f"Unexpected MCMC acceptance rate {acc}"
        )
        assert "acceptance rate" in win.mcmc_info_label.text().lower()
        for i in range(d):
            assert not win.mcmc_columns[i].isHidden()
            assert_curve_has_data(win.mcmc_trace_plots[i],
                                  f"{model_type} trace {i}", 1)
            assert len(bar_items(win.mcmc_hist_plots[i])) >= 1
            assert len(line_items(win.mcmc_trace_plots[i])) >= 2
            mean_i = chain[:, i].mean()
            std_i = chain[:, i].std()
            assert abs(mean_i - st["params_map"][i]) <= max(4.0 * std_i, 1e-6), (
                f"{model_type}: MCMC mean {mean_i} far from MAP "
                f"{st['params_map'][i]}"
            )
        for i in range(d, 3):
            assert win.mcmc_columns[i].isHidden()
        grab_ok(win)
        print(f"[ok] MCMC sampling: {chain.shape}, acceptance={acc:.1%}, "
              f"traces/histograms populated")

        # ---- Full pipeline from scratch ----
        win.generate_btn.click()
        process(app)
        assert win.state is None
        assert not win.pca_btn.isEnabled()
        assert not win.mcmc_btn.isEnabled()
        win.full_btn.click()
        process(app, 5)
        st = win.state
        assert st is not None and st["converged"]
        assert np.allclose(st["params_map"], true_arr, atol=atol, rtol=0)
        assert st["pca_samples"] is not None and st["mcmc_samples"] is not None
        assert np.all(np.isfinite(st["pca_samples"]))
        assert np.all(np.isfinite(st["mcmc_samples"]))
        assert_curve_has_data(win.objective_history_plot,
                              f"{model_type} full objective", 1)

        # Every tab must render visibly
        for tab_idx in range(win.tab_widget.count()):
            win.tab_widget.setCurrentIndex(tab_idx)
            process(app, 3)
            pix = grab_ok(win)
            safe_name = model_type.lower().replace(" ", "_")
            pix.save(os.path.join(save_dir, f"{safe_name}_tab{tab_idx + 1}.png"))
        print(f"[ok] Full pipeline + all 7 tabs rendered (shots in {save_dir})")

    # ---- Model comparison (backend + GUI) ----
    win.model_combo.setCurrentIndex(win.model_combo.findText("1D Poisson"))
    process(app, 4)
    assert win.compare_btn.isEnabled()
    win.compare_btn.click()
    process(app, 10)
    assert win.comparison_results is not None
    assert len(win.comparison_results) == 3
    assert win.comparison_table.rowCount() == 3
    probs = np.asarray(
        [r["posterior_probability"] for r in win.comparison_results],
        dtype=float,
    )
    assert np.all(np.isfinite(probs))
    assert np.all(probs >= 0.0)
    assert abs(float(probs.sum()) - 1.0) < 1e-12
    assert win.comparison_results[0]["model"] in MODEL_SPECS
    win.tab_widget.setCurrentIndex(6)
    process(app, 3)
    grab_ok(win)
    print("[ok] Model comparison: 3 ranked models, posterior probabilities "
          "sum to 1; comparison tab rendered")

    win.close()
    print("\nALL GUI HEADLESS TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
