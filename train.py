# train the model and save its weights

import json
from pathlib import Path

import numpy as np
import torch

from main import (
    L, Q, RESULTS, PINN, alpha, chemical_heating, compute_derivatives,
    methane_consumption, physical_parameters, predict, solve, t_final,
)

WARMUP_STEPS = 10_000
REFINE_STEPS = 12_000
WALL_STEPS = 5_000

def train_global(model, epochs, out, stage):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(42)

    out = Path(out)
    out.mkdir(parents = True, exist_ok = True)
    x, t, values = solve(*((801,401) if stage == 'warmup' else (1601,3201))) # from num. analysis

    # alternating time slices are held out of training and PDE sampling.
    tt, xx = np.meshgrid(t[::2], x, indexing = 'ij')
    X = torch.from_numpy(xx.reshape(-1, 1))
    times = torch.from_numpy(tt.reshape(-1, 1))
    targets = torch.from_numpy(values[::2].transpose(0, 2, 1).reshape(-1, 2).copy())
    # each row = T, Y

    # validation data
    vt, vx = np.meshgrid(t[1::2], x[1::4], indexing = 'ij')
    VX = torch.from_numpy(vx.reshape(-1, 1))
    VT = torch.from_numpy(vt.reshape(-1, 1))
    truth = values[1::2, :, 1::4].transpose(0, 2, 1).reshape(-1, 2)
    # each row = T, Y

    # oversample burning fronts rather than letting cold/burned regions dominate.
    front = torch.where((targets[:, 1] > .01) & (targets[:, 1] < .99))[0]
    # mask containing indices whose concentration satisfies this condition

    # freeze wall network weights/biases during training
    for p in model.wall_network.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(model.network.parameters(), lr = 1e-3 if stage == 'warmup' else 3e-4)
    edge = torch.where(((X[:, 0] < L * .05) | (X[:, 0] > L * .95)) & (targets[:, 0] > 1200) & (times[:, 0] < .0065))[0] # edge subset
    peak = torch.where(targets[:, 0] > 2300)[0] # peak subset

    # validation masks
    validation_front = (truth[:, 1] > .01) & (truth[:, 1] < .99)
    validation_edge = (VX[:, 0].numpy() < L * .05) | (VX[:, 0].numpy() > L * .95)
    history = []
    best = float('inf')
    last_finite = out / 'last_finite.pt'
    torch.save(model.state_dict(), last_finite)

    for epoch in range(epochs):
        model.train()

        # randomly select training indices
        if stage == 'warmup':
            ids = torch.cat([torch.randint(len(X), (768,)), front[torch.randint(len(front), (256,))]])
        else:
            ids = torch.cat([torch.randint(len(X), (512,)), front[torch.randint(len(front), (256,))], edge[torch.randint(len(edge), (128,))], peak[torch.randint(len(peak), (128,))]])

        xp, tp = X[ids], times[ids]
        T,Y = model(xp,tp) # predict T[i] and Y[i] at point xp, tp
        if not (torch.isfinite(T).all() and torch.isfinite(Y).all()):
            raise FloatingPointError(f"Nonfinite predictions at {epoch}; checkpoint: {last_finite}")

        data_loss=((T - targets[ids, 0:1]) / Q).square().mean() + (Y - targets[ids, 1:2]).square().mean()
        loss=data_loss

        # include local-relative residual penalty after some learning
        if epoch >= epochs // 2:
            pids = ids[:64]
            a, b, Tt, Tx, Txx, Yt = compute_derivatives(model, X[pids], times[pids])
            heat = chemical_heating(a, b)
            burn = methane_consumption(a, b)
            scaleT = (Q / t_final + heat.abs() + (alpha * Txx).abs()).detach()
            scaleY = (1 / t_final + burn.abs()).detach()
            physics = ((Tt - alpha * Txx - heat) / scaleT).square().mean() + ((Yt - burn) / scaleY).square().mean()
            loss = loss + 1e-4 * physics
        opt.zero_grad()
        if not torch.isfinite(loss): raise FloatingPointError(f"Nonfinite loss at {epoch}; checkpoint: {last_finite}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite = True)
        opt.step()
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError(f"Nonfinite parameters at {epoch}; checkpoint: {last_finite}")

        if epoch % 100 == 0:
            torch.save(model.state_dict(),last_finite)
        if epoch in (int(.6*epochs),int(.85*epochs)):
            for group in opt.param_groups:group['lr']*=.3

        # validate every 500 epochs
        if epoch % 500 == 0 or epoch == epochs - 1:
            pred = predict(model, VX, VT) # predict for the validation (in batches)
            rmse = np.sqrt(np.mean((pred - truth) ** 2, axis = 0))
            if not np.isfinite(pred).all():
                raise FloatingPointError(f'Nonfinite validation predictions; checkpoint: {last_finite}')
            normalized = (pred - truth) / np.array([Q, 1.])
            score = float((normalized ** 2).mean())
            for mask in (validation_front, validation_edge):
                if mask.any():
                    score += .1 * float((normalized[mask] ** 2).mean())
            if stage == 'warmup':
                score = float((normalized ** 2).mean())
            row = {'epoch': epoch, 'temperature_rmse_K': float(rmse[0]), 'methane_rmse': float(rmse[1]), 'loss': float(loss.detach()), 'selection_score': score}
            history.append(row)
            print(json.dumps(row), flush=True)
            if score < best:
                best = score
                torch.save(model.state_dict(), out/'best.pt')
            (out/'history.json').write_text(json.dumps(history, indent=2, allow_nan=False))
    model.load_state_dict(torch.load(out/'best.pt', weights_only=True))
    for p in model.parameters():
        p.requires_grad_(True)


# fine-tuning near the insulated ends
def train_wall(model, epochs, out):
    torch.manual_seed(43)
    torch.set_num_threads(1)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)

    x, t, u = solve(1601, 3201) # more fine-tuned => more intervals for x/t
    spatial = np.where((x < .0006) | (x > L - .0006))[0] # indices near the insulated ends
    temporal = np.where((t > .0052) & (t < .0065) & (np.arange(len(t)) % 2 == 0))[0] # empirically, this appears to be when the reaction front reaches the ends

    tt, xx = np.meshgrid(t[temporal], x[spatial], indexing='ij')
    X = torch.from_numpy(xx.reshape(-1, 1))
    times = torch.from_numpy(tt.reshape(-1, 1))
    target = torch.from_numpy(u[temporal][:, :, spatial].transpose(0, 2, 1).reshape(-1, 2).copy())

    # validation indices
    vi = np.where((t > .0052) & (t < .0065) & (np.arange(len(t)) % 2 == 1))[0]
    vx = spatial[1::2]
    vt, vxx = np.meshgrid(t[vi], x[vx], indexing='ij')
    VX = torch.from_numpy(vxx.reshape(-1, 1))
    VT = torch.from_numpy(vt.reshape(-1, 1))
    truth = u[vi][:, :, vx].transpose(0, 2, 1).reshape(-1, 2)

    for p in model.network.parameters(): p.requires_grad_(False)
    opt = torch.optim.Adam(model.wall_network.parameters(), lr=1e-3)
    best = float('inf')
    history = []
    torch.save(model.state_dict(), out/'last_finite_wall.pt')

    for epoch in range(epochs):
        model.train()

        # randomly select training indices
        ids = torch.randint(len(X), (1024,))
        a, b = model(X[ids], times[ids])
        error = torch.cat([(a - target[ids, 0:1]) / Q, b - target[ids, 1:2]], 1)
        loss = error.square().mean()
        opt.zero_grad()

        if not torch.isfinite(loss): raise FloatingPointError('Wall training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.wall_network.parameters(), 5, error_if_nonfinite=True)
        opt.step()

        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError(f"Nonfinite wall parameters; checkpoint: {out/'last_finite_wall.pt'}")
        if epoch % 100 == 0:
            torch.save(model.state_dict(),out/'last_finite_wall.pt')
        if epoch in (epochs // 2, epochs * 4 // 5):
            for g in opt.param_groups: g['lr'] *= .3

        # validate every 500 epochs
        if epoch % 500 == 0 or epoch == epochs - 1:
            p = predict(model, VX, VT) # predict for the validation (in batches)
            d = p - truth
            if not np.isfinite(p).all():
                raise FloatingPointError('Nonfinite wall validation predictions')
            rmse = np.sqrt((d * d).mean(0))
            maximum = abs(d).max(0)
            score = float(((d / np.array([Q, 1])) ** 2).mean())
            row = {'epoch': epoch, 'rmse': rmse.tolist(), 'max': maximum.tolist()}
            history.append(row)
            print(json.dumps(row), flush=True)
            if score < best:
                best = score
            torch.save(model.state_dict(), out/'best.pt')
            (out/'wall_history.json').write_text(json.dumps(history, indent=2, allow_nan=False))
    model.load_state_dict(torch.load(out/'best.pt', weights_only=True))
    for p in model.parameters(): p.requires_grad_(True)


def train_model(out=RESULTS):
    out = Path(out)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = PINN()

    print("Warmup", flush=True)
    train_global(model, WARMUP_STEPS, out / "warmup", stage="warmup")
    print("Refinement", flush=True)
    train_global(model, REFINE_STEPS, out / "refine", stage="refine")
    print("Wall correction", flush=True)
    train_wall(model, WALL_STEPS, out)

    (out / "physical_parameters.json").write_text(
        json.dumps(physical_parameters(), indent=2) + "\n"
    )
    print(f"Saved {out / 'best.pt'}")


if __name__ == "__main__":
    train_model()
