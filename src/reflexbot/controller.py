"""A small analog controller described in Ark and compiled with Shem.

The controller is a continuous-time recurrent network, the kind of dynamics
an analog circuit implements naturally (each cell is a leaky integrator,
e.g. a capacitor charged through transconductances):

    tau * dx_i/dt = -x_i + z_i + sum_j g_ij * s_j + sum_k w_ik * tanh(x_k)

    s_j : proximity sensor readings (inputs)
    x_i : cell states (voltages); cells 0 and 1 drive the left / right motor
    m_i = tanh(x_i) : motor command of a motor cell, in [-1, 1]

The trainable parameters (z, g, w) are physical properties of the circuit
(bias currents and coupling conductances), which is the project's thesis:
the learned behaviour lives in the physical system, not in software.

Hardware nonidealities modelled by Shem:
  * mismatch: every g, w and the cell gain are drawn from N(nominal,
    rstd * |nominal|) per fabricated instance (one draw per `args_seed`)
  * transient noise: white noise of std `noise_std` on every cell state
    (only used when the rollout is stochastic)
"""

from dataclasses import dataclass

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from diffrax import Heun

from ark.cdg.cdg import CDG
from ark.optimization.base_module import BaseAnalogCkt
from ark.optimization.opt_compiler import OptCompiler
from ark.specification.attribute_def import AttrDef, AttrDefMismatch
from ark.specification.attribute_type import AnalogAttr, FunctionAttr
from ark.specification.cdg_types import EdgeType, NodeType
from ark.specification.production_rule import ProdRule
from ark.specification.rule_keyword import DST, EDGE, SELF, SRC, VAR
from ark.specification.specification import CDGSpec
from ark.specification.trainable import TrainableMgr

PARAM_RANGE = (-10, 10)


def tanh_act(x):
    # Ark checks the argument count of function attributes via __code__,
    # so this must be a plain Python function (jnp.tanh itself is rejected).
    return jnp.tanh(x)


@dataclass(frozen=True)
class ControllerConfig:
    n_hidden: int = 0            # extra cells beyond the two motor cells
    mismatch_rstd: float = 0.05  # relative std of device mismatch (0 = ideal)
    noise_std: float = 0.0       # transient noise on each cell (stochastic rollouts)
    init: str = "random"         # "random", or "turn_away" = the hand-designed reflex
    init_scale: float = 0.1      # std of the random initial couplings
    turn_away_gain: float = 2.0  # sensor->motor gain used by init="turn_away"
    seed: int = 0                # seed for the initial parameter values


@dataclass
class CompiledController:
    cls: type                   # the compiled Shem module class
    model: BaseAnalogCkt        # an instance with the initial parameters
    sens_idx: jnp.ndarray       # state indices of the sensor (input) nodes
    motor_idx: jnp.ndarray      # state indices of the two motor cells
    n_state: int                # number of controller state variables
    param_names: list           # human-readable name of each analog parameter
    config: ControllerConfig


def build_spec(cfg: ControllerConfig) -> CDGSpec:
    """Ark specification of the controller's node/edge types and dynamics."""
    spec = CDGSpec("reflex-ctrl")

    if cfg.mismatch_rstd > 0:
        gain_def = AttrDefMismatch(attr_type=AnalogAttr((1, 1)), rstd=cfg.mismatch_rstd)
        coupling_def = AttrDefMismatch(attr_type=AnalogAttr(PARAM_RANGE), rstd=cfg.mismatch_rstd)
    else:
        gain_def = AttrDef(attr_type=AnalogAttr((1, 1)))
        coupling_def = AttrDef(attr_type=AnalogAttr(PARAM_RANGE))

    # Sensor input: held at the current sensor reading by the closed loop.
    Sens = NodeType(name="Sens", attrs={"order": 1})
    # Analog cell: leaky integrator with bias z and a (mismatched) gain mm.
    Cell = NodeType(
        name="Cell",
        attrs={"order": 1,
               "attr_def": {"z": AttrDef(attr_type=AnalogAttr(PARAM_RANGE)), "mm": gain_def}},
    )
    # Output nonlinearity of a cell (order 0 = algebraic, no state).
    Act = NodeType(
        name="Act",
        attrs={"order": 0, "attr_def": {"act": AttrDef(attr_type=FunctionAttr(nargs=1))}},
    )
    MapE = EdgeType(name="MapE")
    W = EdgeType(name="W", attrs={"attr_def": {"g": coupling_def}})
    spec.add_cdg_types([Sens, Cell, Act, MapE, W])

    noise = cfg.noise_std if cfg.noise_std > 0 else None
    spec.add_production_rules([
        ProdRule(W, Sens, Cell, DST, DST.mm * EDGE.g * VAR(SRC)),   # sensor -> cell
        ProdRule(W, Sens, Cell, SRC, 0),                            # sensors have no own dynamics
        ProdRule(MapE, Cell, Act, DST, DST.act(VAR(SRC))),          # cell -> its output
        ProdRule(MapE, Cell, Cell, SELF, -VAR(SRC) + SRC.mm * SRC.z, noise_exp=noise),  # leak + bias
        ProdRule(W, Act, Cell, DST, DST.mm * EDGE.g * VAR(SRC)),    # recurrent coupling
    ])
    return spec


def build_controller(cfg: ControllerConfig = ControllerConfig(), n_sensors: int = 2) -> CompiledController:
    """Build the controller graph, compile it with Shem, and return it."""
    spec = build_spec(cfg)
    Sens, Cell, Act = spec.node_type("Sens"), spec.node_type("Cell"), spec.node_type("Act")
    MapE, W = spec.edge_type("MapE"), spec.edge_type("W")

    rng = np.random.default_rng(cfg.seed)
    mgr = TrainableMgr()
    names = []

    def new_param(name, init):
        names.append(name)
        return mgr.new_analog(float(init))

    n_cells = 2 + cfg.n_hidden
    cell_names = ["motorL", "motorR"] + [f"hidden{i}" for i in range(cfg.n_hidden)]
    sens_names = ["sensL", "sensR"][:n_sensors] if n_sensors <= 2 else [f"sens{i}" for i in range(n_sensors)]

    graph = CDG()
    sens = [Sens() for _ in range(n_sensors)]
    cells = [Cell(z=new_param(f"z[{cell_names[i]}]", 0.0), mm=1.0) for i in range(n_cells)]
    acts = [Act(act=tanh_act) for _ in range(n_cells)]

    for c, a in zip(cells, acts):
        graph.connect(MapE(), c, c)
        graph.connect(MapE(), c, a)
    def init_value(kind, i):
        if cfg.init == "random":
            return rng.normal(0, cfg.init_scale)
        if cfg.init == "turn_away":
            # Same reflex as baselines.turn_away_policy: every sensor excites the
            # left motor and inhibits the right one; no recurrence. At steady
            # state x = g . s, so the motor command is tanh(gain * (sL + sR)).
            if kind == "g" and i < 2:
                return cfg.turn_away_gain if i == 0 else -cfg.turn_away_gain
            return 0.0
        raise ValueError(f"unknown init {cfg.init!r}")

    for j, s in enumerate(sens):
        for i, c in enumerate(cells):
            graph.connect(W(g=new_param(f"g[{sens_names[j]}->{cell_names[i]}]",
                                        init_value("g", i))), s, c)
    for k, a in enumerate(acts):
        for i, c in enumerate(cells):
            graph.connect(W(g=new_param(f"w[{cell_names[k]}->{cell_names[i]}]",
                                        init_value("w", i))), a, c)

    cls = OptCompiler().compile(
        "reflex_ctrl", graph, spec, trainable_mgr=mgr, readout_nodes=cells,
        normalize_weight=False, do_clipping=False, aggregate_args_lines=True,
    )
    model = cls(
        init_trainable=(mgr.get_initial_vals("analog"), mgr.get_initial_vals("digital")),
        is_stochastic=cfg.noise_std > 0,
        solver=Heun(),
    )
    sens_idx = jnp.array([model.node_to_init_state_id(s.name) for s in sens])
    motor_idx = jnp.array([model.node_to_init_state_id(c.name) for c in cells[:2]])
    return CompiledController(cls, model, sens_idx, motor_idx, n_cells + n_sensors, names, cfg)


def with_params(model: BaseAnalogCkt, params) -> BaseAnalogCkt:
    """A copy of a compiled Shem module with its analog parameters replaced.

    Lets a trained circuit be rebuilt from `params.npz` (same ControllerConfig,
    then inject) and re-simulated, e.g. for videos or a different hardware
    instance.
    """
    params = jnp.asarray(params, dtype=model.a_trainable.dtype)
    if params.shape != model.a_trainable.shape:
        raise ValueError(f"expected {model.a_trainable.shape} parameters, got {params.shape}")
    return eqx.tree_at(lambda m: m.a_trainable, model, params)


def load_params(path):
    """Read params.npz written by the training script: (analog params, names)."""
    d = np.load(path)
    return d["analog"], [str(n) for n in d["names"]]


def quantize_params(params, bits: int, lo: float = PARAM_RANGE[0], hi: float = PARAM_RANGE[1]):
    """Round analog parameters to a uniform b-bit DAC grid over [lo, hi] (2**bits levels, endpoints included).

    Models programming each coupling conductance / bias current with a b-bit
    converter. bits <= 0 returns the parameters unchanged.
    """
    params = jnp.asarray(params)
    if bits <= 0:
        return params
    step = (hi - lo) / (2 ** bits - 1)
    return jnp.clip(jnp.round((params - lo) / step) * step + lo, lo, hi)
