# EDA Agentic AI

AI-driven physical design closure and ECO optimization for VLSI.

## Project Overview

This project uses ML, CNN and GNN models to predict physical design
problems and recommend ECO actions to achieve faster timing closure.

## Phases

- Phase 1: Data pipeline using OpenROAD Flow Scripts
- Phase 2: Baseline ML prediction (Random Forest, XGBoost)
- Phase 3: ECO dataset generation
- Phase 4: CNN and GNN models
- Phase 5: ECO recommendation engine
- Phase 6: Closed-loop multi-agent validation

## Tools

- Yosys 0.69
- OpenROAD 26Q2
- KLayout 0.30.12
- Platform: nangate45

## Dataset

Designs: gcd, ibex on nangate45
Features: 59 columns from stage JSON files
Targets: WNS, TNS, setup violations, power, area
