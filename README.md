# Bidirectional Physics-Informed Digital Twin for Rock Cutting (LCM / TBM)

Code-only repository implementing a **bidirectional multi-task PyTorch digital twin** for disc-cutter rock cutting:
- **Forward Surrogate (`MultiTaskNet`):** Predicts Normal Force ($F_N$), Rolling Force ($F_R$), and Specific Energy ($SE$) from rock properties and cutter geometry, with an optional geometric physics penalty.
- **Inverse Virtual Sensor (`InversePIMTNet`):** Infers intact rock $\sigma_c$ (UCS) and $\sigma_t$ (BTS) from full or minimal cutting telemetry, regularized with a Specific-Energy monotonicity penalty and $5 \le \text{UCS}/\text{BTS} \le 30$ ratio bounds.
- **Baselines & Diagnostics:** Calibrated Colorado School of Mines (CSM) forward & inverse baselines, 5-shot fine-tuning, LORTO extrapolation, ensemble epistemic uncertainty, KernelSHAP, and learning curves.

![Bidirectional Rock-Cutting Digital Twin Demo](docs/demo_figure.png)
*Synthetic demonstration: forward surrogate Normal Force ($F_N$) parity (left) and inverse virtual sensor UCS/BTS inference constrained within the physical $5 \le \mathrm{UCS}/\mathrm{BTS} \le 30$ envelope (right).*

## Usage

```bash
pip install -r requirements.txt
python src/run_bidirectional_twin.py
```

Run smoke tests (synthetic data, no `SE.xlsx` required):
```bash
pytest tests/test_smoke.py
```
