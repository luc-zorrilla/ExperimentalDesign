# ExperimentalDesign

This project focuses on optimal experiment design with adjoint-accelerated Bayesian inference.

## Project Structure

The repository is organized as follows:

- **Python/** - Core Python simulation and inference code
  - `benchmark_analytical.py` - Benchmark analytical solutions
  - `framework_core.py` - Core framework functions
  - `live_gui/` - GUI application for live parameter adjustment
  - `Python/old/` - Legacy Z* scripts (Z00-Z03)
  - `Python/tests/` - Test files for validation

- **Figures/** - Benchmark figure images
  - `1d_poisson_posterior.png`
  - `density_model_posterior.png`
  - `spherical_poisson_posterior.png`

- **Documents/** - Documentation and markdown files
  - `ANALYTICAL_BENCHMARKS.md`
  - `README.md`
  - `Yoko and Juniper - 2024 - Optimal experiment design with adjoint-accelerated Bayesian inference.pdf`

- **Web** - Empty folder for future web GUI

- **journals/** - Journal-related materials

## Key Features

- Optimal experiment design using adjoint-accelerated Bayesian inference
- 1D Poisson and spherical Poisson experiment design problems
- GUI for live parameter exploration
- Benchmark analyses and comparisons

## Getting Started

### Python Version

```bash
cd /home/lyv/Work/OngoingProjects/LLM/Reorganized/ExperimentalDesign/Python
pip install -r requirements.txt
python live_filament_app.py
```

### Running Tests

```bash
cd /home/lyv/Work/OngoingProjects/LLM/Reorganized/ExperimentalDesign/Python/tests
pytest -v
```

## Repository Organization

This project is part of a larger set of research projects. The reorganization into separate folders enables:
- Clear separation of concerns
- Independent GitHub repos for related projects
- Easy contribution and collaboration on specific aspects

## Citation

If you use this code in your research, please cite the associated paper and reference the GitHub repository.

## License

[Add license information here]
