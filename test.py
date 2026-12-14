# compare the trained model with the fine numerical reference

import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

from main import L, Q, RESULTS, boundary_condition_loss, load_trained_model, predict, solve

matplotlib.use("Agg")
import matplotlib.pyplot as plt

def metrics(pred, true):
    d = pred - true
    return {name: {'rmse': float(np.sqrt((d[: ,j] ** 2).mean())),
                  'mae': float(abs(d[: ,j]).mean()),
                  'max_absolute_error':float(abs(d[:, j]).max())}
            for j, name in enumerate(['temperature_K', 'methane_fraction'])}


def evaluate(out=RESULTS):
    torch.set_num_threads(1)
    out=Path(out)
    model=load_trained_model(out/'best.pt')

    # retrieve the approximated "true" values
    x, t, u = solve(3201, 6401)
    # odd indices keeps points between those sampled in the coarse grid
    xt = x[1::8]
    ts = t[1::8]

    tt, xx = np.meshgrid(ts, xt, indexing='ij')
    X = torch.from_numpy(xx.reshape(-1, 1))
    times = torch.from_numpy(tt.reshape(-1, 1))
    true = u[1::8, :, 1::8].transpose(0, 2, 1).reshape(-1, 2)
    pred = predict(model, X, times)

    if not np.isfinite(pred).all():
        raise FloatingPointError('Nonfinite test prediction')
    report={'test_points':len(X),'test_grid':'3201 x 6401; every eighth odd time and spatial node; no training or validation points',
            'overall':metrics(pred,true)}

    # use front mask
    front = (true[:, 1] > .01) & (true[:, 1] < .99)
    report['reaction_front'] = metrics(pred[front], true[front])
    report['range'] = {'temperature_K':[float(pred[:,0].min()),float(pred[:,0].max())],
                     'methane_fraction':[float(pred[:,1].min()),float(pred[:,1].max())]}
    report['by_time_seconds'] = {}

    # check specific time indices for discrepancies
    for index in (1, 64, 192, 640, 3200, 6400):
        px = torch.from_numpy(x.reshape(-1, 1))
        pt = torch.full_like(px, float(t[index]))
        report['by_time_seconds'][str(float(t[index]))] = metrics(predict(model,px,pt), u[index].T)
    px = torch.from_numpy(x.reshape(-1, 1))
    initial = predict(model, px, torch.zeros_like(px))
    report['initial_max_error'] = abs(initial - u[0].T).max(axis=0).tolist()

    # use endpoints for trapezoidal integration of the insulated-system energy.
    et, ex = np.meshgrid(t[::64], x[::8], indexing='ij')
    energy_pred = predict(model, torch.from_numpy(ex.reshape(-1, 1)), torch.from_numpy(et.reshape(-1, 1))).reshape(len(t[::64]), len(x[::8]), 2)
    energy = np.trapezoid(energy_pred[:, :, 0] + Q * energy_pred[:, :, 1], x[::8], axis=1) / L
    report['max_mean_energy_drift_K'] = float(abs(energy - energy[0]).max())
    report['boundary_loss'] = float(boundary_condition_loss(model, torch.from_numpy(t[::64].reshape(-1, 1))).detach())
    report['symmetry_max_error'] = abs(predict(model, L - X[:1000], times[:1000]) - pred[:1000]).max(axis=0).tolist()
    coarse = solve(1601, 3201)[2]
    report['reference_refinement'] = metrics(coarse.transpose(0, 2, 1).reshape(-1, 2), u[::2, :, ::2].transpose(0, 2, 1).reshape(-1, 2))

    # explicit accuracy gates, both global accuracy and front accuracy matter.
    checks = {'temperature_rmse_below_30_K': report['overall']['temperature_K']['rmse'] < 30,
            'methane_rmse_below_0_02': report['overall']['methane_fraction']['rmse'] < .02,
            'front_temperature_rmse_below_100_K': report['reaction_front']['temperature_K']['rmse'] < 100,
            'front_methane_rmse_below_0_1': report['reaction_front']['methane_fraction']['rmse'] < .1,
            'energy_drift_below_30_K': report['max_mean_energy_drift_K'] < 30,
            'maximum_temperature_error_below_200_K': report['overall']['temperature_K']['max_absolute_error'] < 200,
            'maximum_methane_error_below_0_15': report['overall']['methane_fraction']['max_absolute_error'] < .15}
    report['acceptance_checks'] = checks
    report['passed'] = all(checks.values())
    (out/'metrics.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    np.savez_compressed(out/'test_predictions.npz', x=xt, t=ts, reference=true.reshape(len(ts), len(xt), 2), prediction=pred.reshape(len(ts), len(xt), 2))
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for col, index in enumerate((64, 192, 640, 6400)):
        p = predict(model, px, torch.full_like(px, float(t[index])))
        for j, label in enumerate(('Temperature (K)','Methane fraction')):
            axes[j, col].plot(x * 1000, u[index,j], label='Independent reference')
            axes[j, col].plot(x * 1000, p[:,j], '--', label='Reference-assisted PINN')
            axes[j, col].set(title=f'{t[index] * 1000:.2f} ms', xlabel='Position (mm)', ylabel=label)
            axes[j, col].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/'comparison.png', dpi=150)
    plt.close(fig)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    try:
        report = evaluate()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from None
    raise SystemExit(0 if report["passed"] else 1)
