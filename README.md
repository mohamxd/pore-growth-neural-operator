# Pore-Scale Mineral Growth Surrogate

Code accompanying the research paper *Learning Pore-Scale Mineral Growth: Neural Operators for Reactive Transport and Interface Evolution*.

## Overview

This project implements a coupled neural operator surrogate for predicting mineral precipitation, evolving grain boundaries, and surrounding fluid flow and concentration fields.

The framework combines:
- **Flow FNO:** Predicts fluid velocity from grain geometry.
- **Boundary operator:** Predicts interface motion and surface-coverage evolution using periodic convolutions and self-attention.
- **Concentration FNO:** Predicts concentration-field evolution.

## Dataset and Evaluation

The framework is developed using 75 pore-scale calcite precipitation simulations covering five initial grain geometries and 15 Péclet-Damköhler combinations.

Evaluation includes temporal extrapolation, held-out Pe-Da combinations, and unseen grain geometries.

## Requirements

Python, PyTorch, NumPy, and supporting scientific computing libraries.

## Reference

Latrach, M. A., Nguyen, T. T. T., and Saraji, S. *Learning Pore-Scale Mineral Growth: Neural Operators for Reactive Transport and Interface Evolution*. Manuscript under preparation.
