# Physical equations, neural model, and numerical reference solver

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)

RESULTS = Path("accuracy_results_anchored")

L = 0.01 # 1cm
t_final = 0.01 # 10ms

T_ambient = 300.0 # K
T_peak = 1200.0
sigma = 0.0005 # m


# find the initial temp. of a given position x.
# pass tensor of positions; receive tensor of temperatures along rod
def initial_temperature(x):
    x_center = L / 2

    return T_ambient + (T_peak - T_ambient) * torch.exp(
        -((x - x_center) ** 2) / (2 * sigma**2)
    )


A = 1.0e7 # 1/s
Ea = 80_000.0 # J/mol
R = 8.314 # J/(mol * K)
Q = 1500.0 # K


# functions for the diff. eqs
# via Arrhenius equation
def reaction_rate(T):
    return A * torch.exp(-Ea / (R * T)) # 1/s


def methane_consumption(T, Y):
    return -1 * reaction_rate(T) * Y


def chemical_heating(T, Y):
    return Q * reaction_rate(T) * Y

thermal_conductivity = 0.05 # W / (m * K)
density = 1.0 # kg / m^3
specific_heat = 1000.0 # J / (kg * K)

alpha = thermal_conductivity / (density * specific_heat)

thermal_conductivity = 0.05 # W / (m * K)
density = 1.0 # kg / m^3
specific_heat = 1000.0 # J / (kg * K)

alpha = thermal_conductivity / (density * specific_heat)

tau = 1.0 / reaction_rate(
    torch.tensor([[T_peak]])
).item()


class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('frequencies', torch.arange(1,5).reshape(1,-1)) # input feature encoding

        # 5 features => 2 output neurons (3 hidden, 96-neuron layers)
        self.network = nn.Sequential(nn.Linear(5,96), nn.Tanh(), nn.Linear(96,96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh(), nn.Linear(96,2))

        # local initialization must not change the global training RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(43)

            # 2 features => 2 output neurons
            self.wall_network = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))

        # zero wall network's weights & biases
        nn.init.zeros_(self.wall_network[-1].weight)
        nn.init.zeros_(self.wall_network[-1].bias)

    def forward(self, x, t):
        # for each input coordinate, generate five features
        time = torch.log1p(t / tau)
        features = torch.cat([torch.cos(2 * torch.pi * x / L * self.frequencies), time], dim = 1)

        wall_space = (1 - features[:, 0:1]) / .02
        wall_time = (t - .00585) / .00005
        envelope = torch.exp(-wall_space.square() - ((t - .00585) / .0004) ** 4)
        correction = self.wall_network(torch.cat([wall_space, wall_time], dim = 1))

        # invoke the main network, combining wall network output
        raw_T, raw_Y = (self.network(features) + envelope * correction).split(1, dim = 1)
        z0 = torch.log(torch.expm1((initial_temperature(x) - 1) / Q))
        gate = -torch.expm1(-t / tau)
        T = 1 + Q * torch.nn.functional.softplus(z0 + gate * raw_T)
        Y = torch.exp(-(t / tau) * torch.nn.functional.softplus(raw_Y))
        return T, Y


# find derivatives of the model's predicted function to validate physics and impose loss
def compute_derivatives(model, x, t):
    x = x.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)

    T, Y = model(x, t)

    T_t = torch.autograd.grad(
        outputs=T,
        inputs=t,
        grad_outputs=torch.ones_like(T),
        create_graph=True
    )[0]

    T_x = torch.autograd.grad(
        outputs=T,
        inputs=x,
        grad_outputs=torch.ones_like(T),
        create_graph=True
    )[0]

    T_xx = torch.autograd.grad(
        outputs=T_x,
        inputs=x,
        grad_outputs=torch.ones_like(T_x),
        create_graph=True
    )[0]

    Y_t = torch.autograd.grad(
        outputs=Y,
        inputs=t,
        grad_outputs=torch.ones_like(Y),
        create_graph=True
    )[0]

    return T, Y, T_t, T_x, T_xx, Y_t


def boundary_condition_loss(model, t):
    x_left = torch.zeros_like(t).requires_grad_(True)
    x_right = torch.full_like(t, L).requires_grad_(True)

    T_left, _ = model(x_left, t)
    T_right, _ = model(x_right, t)

    T_x_left = torch.autograd.grad(
        outputs=T_left,
        inputs=x_left,
        grad_outputs=torch.ones_like(T_left),
        create_graph=True
    )[0]

    T_x_right = torch.autograd.grad(
        outputs=T_right,
        inputs=x_right,
        grad_outputs=torch.ones_like(T_right),
        create_graph=True
    )[0]

    left_error = (L / 1500.0) * T_x_left
    right_error = (L / 1500.0) * T_x_right

    left_loss = torch.mean(left_error**2)
    right_loss = torch.mean(right_error**2)

    return left_loss + right_loss


def physical_parameters():
    return {name: globals()[name] for name in
            ("L", "t_final", "T_ambient", "T_peak", "sigma", "A", "Ea", "R", "Q", "alpha")}


def load_trained_model(checkpoint=RESULTS / "best.pt"):
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Trained model not found: {checkpoint}. Run python train.py first.")
    metadata = checkpoint.parent / "physical_parameters.json"
    if not metadata.exists() or json.loads(metadata.read_text()) != physical_parameters():
        raise ValueError("Checkpoint parameters are missing or differ from this configuration; retrain the model")
    model = PINN()
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    model.eval()
    return model


# derive temp + methane concentration at every spatial position x and time t
# use laplacian calculation for spatial derivatives
# use RK4 for time integration
# store results in .npz file
def solve(n_x=801, n_t=401, cache_dir='reference_cache'):
    path = Path(cache_dir)/f'reference_{n_x}_{n_t}.npz'

    # include the physical parameters in the cache as a signature, so edits won't reuse stale data.
    # if cache has previous values, use those
    signature = np.array([L, t_final, T_ambient, T_peak, sigma, A, Ea, R, Q, alpha])
    if path.exists():
        with np.load(path) as data:
            if np.array_equal(data['signature'], signature):
                return data['x'].copy(), data['t'].copy(), data['values'].copy()

    # create arrays/tensors for x & t values.
    x = np.linspace(0, L, n_x)
    t = np.linspace(0, t_final, n_t)
    dx = x[1] - x[0]

    # dx imposes constraint on dt. dt needs substeps for accurate integration
    substeps = int(np.ceil((t[1]-t[0]) / min(1e-6,0.2 * (dx ** 2) / alpha)))
    dt = (t[1] - t[0]) / substeps

    # create methane/temperature array across time + space axes
    u = np.stack([T_ambient + (T_peak - T_ambient) * np.exp(-(x - L / 2) ** 2 / (2 * sigma ** 2)), np.ones(n_x)]) # initial profile
    values = np.empty((n_t, 2, n_x)) # [time, methane/temperature, position]
    values[0] = u

    # find instantaneous ROC of temp/methane concentration, given current time
    def rhs(v):
        T,Y = v # temperature as function of x, concentration as function of x

        # to use RK4, need to express PDE as ODE (spatial discretization)
        # array to measure local spatial curvature of temperature
        # i.e., whether heat diffusion => heating/cooling at each position
        lap = np.empty_like(T)

        # representing *dT/*dx
        lap[1:-1] = T[:-2] - 2 * T[1:-1] + T[2:]

        # boundary conditions (reflect inner neighbor to outer "ghost" neighbor)
        lap[0] = 2 * (T[1] - T[0])
        lap[-1] = 2 * (T[-2] - T[-1])

        # approx. diff eq values for *dT/*dt and *dY/*dt
        burn = A * np.exp(-Ea / (R * T)) * Y
        return np.stack([alpha * lap / dx ** 2 + Q * burn, -burn])

    # Runge-Kutta method (RK4)
    # evaluate ROC 4 times at diff. estimated intermediate states
    for i in range(1,n_t): # iterate over each time interval
        for _ in range(substeps):
            k1 = rhs(u) # k1 = f(t_n, y_n), i.e. slope at beginning of interval, using y
            k2 = rhs(u + k1 * dt / 2) # i.e. slope at midpoint of interval, using y and k1
            k3 = rhs(u + k2 * dt / 2) # i.e. slope at midpoint, using y and k2
            k4 = rhs(u + k3 * dt) # i.e. slope at end of interval, using y and k3
            u += dt * (k1 + (2 * k2) + (2 * k3) + k4) / 6 # weighted average
        if not np.isfinite(u).all() or (u[0] <= 0).any():
            raise FloatingPointError('Invalid numerical reference')
        values[i] = u
    # values stores derived temp. + methane concentration, at each x interval, at each t interval

    path.parent.mkdir(parents = True, exist_ok = True)
    np.savez_compressed(path, x = x, t = t, values = values, signature = signature)
    return x, t, values


def predict(model,x,t,batch=4096):
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.cat(model(a,b),dim=1) for a,b in zip(x.split(batch),t.split(batch))]).numpy()
