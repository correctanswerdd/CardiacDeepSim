"""Step 04: Table 1 (MSE of Vm, Cai, CaSR, Cass for the LSTM-assisted simulation and the Neural ODE).

Both models start from the same point of the test set and simulate one cycle (500 steps); Eq. (9) is the mean
squared error over these 500 steps and all 576 cells, each attribute rescaled to [-1, 1].

The start point is step 2067 of the test set. The Neural ODE draws z0 from q(z0) with a fixed seed
(common.NODE_SEED).

    python3 04_evaluate/table1.py [--checkpoints checkpoints|outputs/03_train] [--start 2067]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (ATTRS, CYCLE_LEN, NODE_SEED, ROOT, checkpoint_args, load_lstm, load_node,  # noqa: E402
                    lstm_simulate, mse_per_attr, node_simulate, out_dir, test_data, write_json)

TABLE1_START = 2067

args = checkpoint_args(extra=lambda p: p.add_argument("--start", type=int, default=TABLE1_START))
data = test_data()
s = args.start

mse = {
    "Neural ODE Simulation": mse_per_attr(node_simulate(load_node(args.node), data, s, n_cycles=2), data, s),
    "LSTM-assisted Simulation": mse_per_attr(lstm_simulate(load_lstm(args.lstm), data, s, CYCLE_LEN), data, s),
}

rows = ["| | " + " | ".join(ATTRS) + " |", "|---|" + "---|" * len(ATTRS)]
for model, values in mse.items():
    rows.append(f"| {model} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
print("\n".join(rows))

d = out_dir("04_evaluate")
write_json(os.path.join(d, "table1.json"), {
    "start_in_test_set": s, "steps": CYCLE_LEN, "node_seed": NODE_SEED,
    "checkpoints": {"lstm": os.path.relpath(args.lstm, ROOT), "node": os.path.relpath(args.node, ROOT)},
    "attributes": ATTRS, "mse": mse})
with open(os.path.join(d, "table1.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(rows) + "\n")
