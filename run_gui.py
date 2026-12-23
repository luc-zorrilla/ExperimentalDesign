#!/usr/bin/env python3
"""Launcher for the Bayesian Inference GUI."""

import sys
import os

# Add the project directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from live_gui.app import main

if __name__ == "__main__":
    sys.exit(main())