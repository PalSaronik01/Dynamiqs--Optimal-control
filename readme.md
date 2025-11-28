# Quantum Optimal Control — Cavity–Qubit System  
This repository contains a complete mathematical and computational solution for the Dynamiqs "Quantum Control of a Cavity Coupled to a Qubit" challenge.

## Contents
- `report.tex` — A complete 20-page expanded LaTeX report  
- `src/optimal_control.py` — CPU-only JAX + Dynamiqs GRAPE optimizer  
- `src/utils.py` — Utility functions  
- `submission/submission_example.json` — Example format for challenge submission  
- `requirements.txt` — Required Python dependencies  

## Running the Code
Create an environment:

```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
