# Deep-Learning-Assisted Cardiac Electrophysiology Simulation (WSC 2023): reproduce the paper table and figures

## 1. Install

- Docker
- bash (on Windows: Git Bash or WSL)
- NVIDIA GPU for step 3

```
docker build -f Dockerfile.sim -t cds-sim:2026-11 .
docker build -t cds-torch:2026-11 .
```

## 2. Steps

Run from this folder, one command per step, in order:

```
./run.sh simulate
./run.sh make-data
./run.sh train lstm
./run.sh train node
./run.sh evaluate table1
./run.sh figures fig1_traces
./run.sh figures fig2_vm_comparison
./run.sh figures fig3_long_term
./run.sh figures fig4_propagation
```

| Step | Script | Input | Output (`outputs/`) |
|---|---|---|---|
| 1 | `01_simulate/simulate.py` | none (cbcbeat simulation) | `01_simulate/tissue_simulation.pickle` |
| 2 | `02_make_data/make_data.py` | `01_simulate/tissue_simulation.pickle` or `published/tissue_simulation_paper.pickle` | `02_make_data/tissue_dataset.npy` |
| 3 | `03_train/train_lstm.py` | `02_make_data/tissue_dataset.npy` | `03_train/LSTM.pt` |
| 3 | `03_train/train_node.py` | `02_make_data/tissue_dataset.npy` | `03_train/NeuralODE.pt` |
| 4 | `04_evaluate/table1.py` | `02_make_data/tissue_dataset.npy`, `checkpoints/` | `04_evaluate/table1.md` |
| 5 | `05_figures/fig1_traces.py` | `02_make_data/tissue_dataset.npy` | `05_figures/fig1_trace_*.png` |
| 5 | `05_figures/fig2_vm_comparison.py` | `02_make_data/tissue_dataset.npy`, `checkpoints/` | `05_figures/fig2_vm_comparison.png` |
| 5 | `05_figures/fig3_long_term.py` | `02_make_data/tissue_dataset.npy`, `checkpoints/` | `05_figures/fig3_long_term.png` |
| 5 | `05_figures/fig4_propagation.py` | `02_make_data/tissue_dataset.npy`, `checkpoints/` | `05_figures/fig4a_lstm.png`, `05_figures/fig4b_golden_standard.png` |

## 3. Paper items

| Paper item | Script | Output |
|---|---|---|
| Table 1 (MSE) | `04_evaluate/table1.py` | `04_evaluate/table1.md` |
| Fig 1 (diagram) | Drawn directly in PPT | |
| Fig 1 (signal traces) | `05_figures/fig1_traces.py` | `05_figures/fig1_trace_*.png` |
| Fig 2 | `05_figures/fig2_vm_comparison.py` | `05_figures/fig2_vm_comparison.png` |
| Fig 3 | `05_figures/fig3_long_term.py` | `05_figures/fig3_long_term.png` |
| Fig 4 | `05_figures/fig4_propagation.py` | `05_figures/fig4a_lstm.png`, `05_figures/fig4b_golden_standard.png` |
