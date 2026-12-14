# Physics-Informed Neural Network for Methane Combustion

This project builds and evaluates a neural model of heat diffusion and methane consumption along a 1 cm line over 10 ms. A numerical solver generates the training data. The neural network learns to predict temperature and remaining methane at any position and time in that interval, with a training penalty for violating the governing equations.

## Physical Situation and Governing Equations

### Chemical Reaction

The exothermic reaction being examined is methane combustion, in which methane reacts with oxygen and yields carbon dioxide, water, and heat. Oxygen presence is assumed.

```math
\mathrm{CH_4 + 2O_2 \rightarrow CO_2 + 2H_2O} + \text{heat}
```

The model tracks temperature and remaining methane content. Combustion is represented with a single Arrhenius consumption rate and a fixed heat release per unit of methane consumed.

### Initial and Boundary Conditions

- **Domain length:** 1 cm
- **Simulation duration:** 10 ms
- **Initial ambient temperature:** 300 K
- **Initial hot spot:** A centered Gaussian hot spot peaking at 1200 K
- **Initial remaining methane fraction:** 1.0 everywhere
- **Boundary conditions:** Both ends of the line are insulated.

### Governing Physical Processes

The governing physical processes are as follows:

- **Heat diffusion:** Heat diffuses from hotter areas to colder areas.
- **Chemical heat generation:** The chemical reaction produces heat, increasing local temperatures in the reaction region.
- **Methane consumption:** The reaction consumes methane, reducing its local concentration in the reaction region.

These governing processes deal with the rates of change of temperature and methane concentration, which vary spatially and temporally. The model couples a heat equation in space and time with a methane consumption equation in time at each position.

### Conservation of Energy

The conservation of energy describes how temperature changes due to heat diffusion and chemical reactions, while the conservation of species governs how methane concentration changes as methane is consumed.

Consider a stationary slice on the line from x to x + Δx, with unit cross-sectional area, where:

| Symbol | Description |
|---|---|
| T | Temperature |
| q | Heat flux |
| ρ | Density |
| cₚ | Specific heat capacity |
| S | Chemical heat generated per unit volume per second |
| κ | Thermal conductivity |
| α | Thermal diffusivity |

The energy balance over this slice is:

```math
\frac{d}{dt}\int_x^{x+\Delta x}\rho c_p T(s,t)\,ds
= q(x,t)-q(x+\Delta x,t)
+ \int_x^{x+\Delta x}S(s,t)\,ds
```

The model assumes density ρ and specific heat cₚ are constant throughout the domain and over time, including as methane is consumed.

Dividing both sides by Δx and taking the limit as Δx → 0, we derive:

```math
\rho c_p\frac{\partial T}{\partial t}
= -\frac{\partial q}{\partial x}+S
\qquad (1)
```

Fourier's law of heat conduction dictates that heat flows from hotter regions to colder regions, with constant κ representing thermal conductivity.

```math
q=-\kappa\frac{\partial T}{\partial x}
\qquad (2)
```

Differentiating with respect to x:

```math
-\frac{\partial q}{\partial x}
= -\frac{\partial}{\partial x}
\left(-\kappa\frac{\partial T}{\partial x}\right)
= \kappa\frac{\partial^2 T}{\partial x^2}
```

Substituting into our equation for conservation of energy (1):

```math
\rho c_p\frac{\partial T}{\partial t}
= \kappa\frac{\partial^2 T}{\partial x^2}+S
\qquad (3)
```

### Conservation of Methane

As the project assumes no methane transport, methane concentration at a fixed position changes only via chemical consumption. Therefore, conservation of methane includes a reaction sink.

The project also assumes that the methane disappearance rate is proportional to the local methane concentration C, with proportionality coefficient k(T).

Thus, methane consumption per unit volume per second is:

```math
k(T)C
```

And:

```math
\frac{\partial C}{\partial t}=-k(T)C
\qquad (4)
```

If Y is the fraction of initial methane remaining, and C₀ is the initial methane concentration, then:

```math
Y=\frac{C}{C_0}
```

Differentiating with respect to time:

```math
\frac{\partial Y}{\partial t}
= \frac{1}{C_0}\frac{\partial C}{\partial t}
\qquad (5)
```

Substituting equation (4):

```math
\frac{\partial Y}{\partial t}
= -k(T)\frac{C}{C_0}
```

Or:

```math
\frac{\partial Y}{\partial t}=-k(T)Y
\qquad (6)
```

### Chemical Heat Generation

The project assumes a fixed amount of heat per unit of methane consumed. Q = 1500 K is the temperature rise associated with consumption of one full unit of Y.

Using the methane consumption rate, the chemical heating rate, in terms of temperature rise per second, can be represented as:

```math
Q\left(-\frac{\partial Y}{\partial t}\right)
= Qk(T)Y
```

Multiplying by the volumetric heat capacity, the chemical energy generated per unit volume per second is represented as:

```math
S=\rho c_p Qk(T)Y
\qquad (7)
```

Substituting equation (7) into equation (3), we have:

```math
\rho c_p\frac{\partial T}{\partial t}
= \kappa\frac{\partial^2 T}{\partial x^2}
+ \rho c_p Qk(T)Y
```

Simplifying:

```math
\frac{\partial T}{\partial t}
= \frac{\kappa}{\rho c_p}
\frac{\partial^2 T}{\partial x^2}
+ Qk(T)Y
```

Defining thermal diffusivity as:

```math
\alpha=\frac{\kappa}{\rho c_p}
\qquad (8)
```

We obtain the coupled system:

```math
\frac{\partial T}{\partial t}
= \alpha\frac{\partial^2 T}{\partial x^2}
+ Qk(T)Y
\qquad (9)
```

```math
\frac{\partial Y}{\partial t}=-k(T)Y
\qquad (10)
```

### Arrhenius Reaction Kinetics

To establish the temperature dependence of the reaction rate coefficient k(T), we employ the Arrhenius equation:

```math
k(T)=Ae^{-\frac{E_a}{RT}}
```

Where:

| Symbol | Description |
|---|---|
| k(T) | Temperature-dependent reaction rate coefficient |
| A | Pre-exponential factor |
| Eₐ | Activation energy |
| R | Universal gas constant |
| T | Absolute temperature |

### Final Coupled Governing Equations

Substituting the Arrhenius equation yields our coupled governing differential equations:

**Temperature:**

```math
\boxed{
\frac{\partial T}{\partial t}
= \alpha\frac{\partial^2 T}{\partial x^2}
+ QAe^{-\frac{E_a}{RT}}Y
}
\qquad (11)
```

**Remaining methane fraction:**

```math
\boxed{
\frac{\partial Y}{\partial t}
= -Ae^{-\frac{E_a}{RT}}Y
}
\qquad (12)
```

### Boundary Conditions

In assuming insulated endpoints, no heat is transferred across either boundary. Therefore, by Fourier's law:

```math
q=-\kappa\frac{\partial T}{\partial x}=0,
\qquad x\in\{0,L\}
```

Equivalently:

```math
\frac{\partial T}{\partial x}(0,t)
= \frac{\partial T}{\partial x}(L,t)
= 0
```

These are homogeneous Neumann boundary conditions.

The equations are coupled because temperature determines the reaction rate (and thus the methane consumption rate), and methane consumption determines the heat source that changes temperature.

## Numerical Reference and Model Training

### Numerical Reference Solver

The reference solver uses finite differences in space and fourth-order Runge–Kutta (RK4) in time.

The solver approximates the temperature curvature from neighboring grid values, evaluates both equations to obtain the local rates of change, and combines four rate evaluations per RK4 step.

Starting from the initial temperature and methane profiles, it leverages these rate-of-change approximations to advance the state on a grid, generating physics-based data and saving snapshots at regular time intervals.

The solver grid supplies reference targets. Training samples batches from selected time slices, while other slices are held out for validation.

Overall, the mapping the model learns is:

```math
(x,t)\longmapsto(T,Y)
```

### Neural Network and Training

The neural network takes (x, t) and returns (T, Y) in one forward pass. Its output formulas enforce the initial conditions, and its spatial features encode left–right symmetry.

Training proceeds in three stages:

#### 1. Warmup

Fits the overall solution on a coarse grid and samples extra points at the reaction fronts.

#### 2. Refinement

Uses a finer grid and gives additional attention to fronts, hot regions, and the ends.

In the second half of both global stages, PyTorch differentiates the predictions with respect to position and time and adds a penalty for mismatch with the governing equations.

#### 3. Wall Correction

Freezes the main network and fits a separate local correction to solver values near the ends around the time the methane combustion reaction fronts reach them.

### Physics-Informed Learning

This is a **reference-assisted physics-informed neural network (PINN)**. The numerical targets supply the main training signal, and the differential-equation residual encourages the predictions to follow the modeled physics.

## Testing Results

The saved checkpoint was evaluated at **320,000 held-out coordinates** against a finer-grid solution of the same equations.

**All seven acceptance checks passed in the saved run.**

| Error Measure | Temperature | Remaining Methane Fraction |
|---|---:|---:|
| Overall RMSE | 8.44 K | 0.30 percentage points |
| Reaction-front RMSE | 22.51 K | 2.37 percentage points |
| Maximum sampled absolute error | 199.19 K | 12.49 percentage points |

<img width="2400" height="1050" alt="image" src="https://github.com/user-attachments/assets/3b74a135-7579-4849-9296-a79b8cecc294" />

### Interpretation and Limitations

The reaction fronts are the hardest regions to predict. A small shift in where the model places a steep front can produce a large error at a single point, so the overall RMSE gives an incomplete picture.

The results quantify agreement with the numerical solver for this particular setup. Accuracy against physical combustion measurements or under different initial conditions remains untested.

The results quantify agreement with the numerical solver for this particular setup. Accuracy against physical combustion measurements or under different initial conditions remains untested.
