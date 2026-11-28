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
import jax
import jax.numpy as jnp
import numpy as np
from diffrax import Heun

from ark.cdg.cdg import CDG
from ark.optimization.base_module import BaseAnalogCkt
from ark.optimization.opt_compiler import OptCompiler
from ark.specification.attribute_def import AttrDef, AttrDefMismatch
from ark.specification.attribute_type import AnalogAttr, DigitalAttr, FunctionAttr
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
    train_bits: int = 0          # > 0: couplings and biases are b-bit digital trainables (Shem Gumbel-softmax)
    logit_sharpness: float = 2.0 # initial logits = -sharpness * ((level - init) / step)^2
    clip_params: bool = False    # straight-through clip of every trainable to its attribute range inside make_args
    w_range: tuple = PARAM_RANGE # range of the recurrent couplings (a separate edge type when it differs from PARAM_RANGE)
    train_tau: bool = False      # each cell's rate r = tau_0 / tau_i is a trainable (mismatched) attribute in RATE_RANGE (analog only)
    z_range: tuple = PARAM_RANGE # clip range of the cell biases with clip_params ((0, 0) = bias-free circuit)
    mismatch_positive: bool = False  # fold every mismatch factor to |factor| in the rollout (analog only): no sign flips


@dataclass
class CompiledController:
    cls: type                   # the compiled Shem module class
    model: BaseAnalogCkt        # an instance with the initial parameters
    sens_idx: jnp.ndarray       # state indices of the sensor (input) nodes
    motor_idx: jnp.ndarray      # state indices of the two motor cells
    n_state: int                # number of controller state variables
    param_names: list           # human-readable name of each analog parameter
    config: ControllerConfig
    hidden_idx: jnp.ndarray = None   # state indices of the hidden cells (empty without hidden cells)
    param_lo: jnp.ndarray = None     # per-parameter clip range (used when config.clip_params)
    param_hi: jnp.ndarray = None
    nominal_model: BaseAnalogCkt = None  # twin compiled with a vanishing mismatch (set when config.mismatch_positive)

    def clip(self, params):
        """Straight-through clip of an analog parameter vector to its per-kind range (identity unless clip_params)."""
        if not self.config.clip_params or self.config.train_bits > 0:
            return params
        clipped = jnp.clip(params, self.param_lo, self.param_hi)
        return params + jax.lax.stop_gradient(clipped - params)


RATE_RANGE = (0.25, 4.0)   # trainable rate r = tau_0 / tau_i: time constants from 4 tau_0 down to tau_0 / 4
NOMINAL_RSTD = 1e-9        # mismatch of the "nominal twin": same compiled layout and random draws, factors 1 + 1e-9 xi


def build_spec(cfg: ControllerConfig) -> CDGSpec:
    """Ark specification of the controller's node/edge types and dynamics."""
    spec = CDGSpec("reflex-ctrl")
    if cfg.train_tau and cfg.train_bits > 0:
        raise ValueError("train_tau is an analog-only option (train_bits must be 0)")

    # Couplings and biases: analog values in PARAM_RANGE, or (train_bits > 0) a choice among
    # the levels of a b-bit DAC, trained through Shem's Gumbel-softmax relaxation.
    param_type = DigitalAttr(dac_grid(cfg.train_bits)) if cfg.train_bits > 0 else AnalogAttr(PARAM_RANGE)
    if cfg.mismatch_rstd > 0:
        gain_def = AttrDefMismatch(attr_type=AnalogAttr((1, 1)), rstd=cfg.mismatch_rstd)
        coupling_def = AttrDefMismatch(attr_type=param_type, rstd=cfg.mismatch_rstd)
    else:
        gain_def = AttrDef(attr_type=AnalogAttr((1, 1)))
        coupling_def = AttrDef(attr_type=param_type)

    # Sensor input: held at the current sensor reading by the closed loop.
    Sens = NodeType(name="Sens", attrs={"order": 1})
    # Analog cell: leaky integrator with bias z and a (mismatched) gain mm.
    bias_def = (AttrDefMismatch(attr_type=param_type, rstd=cfg.mismatch_rstd) if cfg.mismatch_rstd > 0
                else AttrDef(attr_type=param_type)) if cfg.train_bits > 0 else AttrDef(attr_type=AnalogAttr(PARAM_RANGE))
    cell_attrs = {"z": bias_def, "mm": gain_def}
    if cfg.train_tau:
        # Trainable per-cell rate: the cell's derivative is scaled by r (tau_i = tau_0 / r_i), mismatched like the gain.
        rate_type = AnalogAttr(RATE_RANGE)
        cell_attrs["r"] = (AttrDefMismatch(attr_type=rate_type, rstd=cfg.mismatch_rstd) if cfg.mismatch_rstd > 0
                           else AttrDef(attr_type=rate_type))
    Cell = NodeType(
        name="Cell",
        attrs={"order": 1, "attr_def": cell_attrs},
    )
    # Output nonlinearity of a cell (order 0 = algebraic, no state).
    Act = NodeType(
        name="Act",
        attrs={"order": 0, "attr_def": {"act": AttrDef(attr_type=FunctionAttr(nargs=1))}},
    )
    MapE = EdgeType(name="MapE")
    W = EdgeType(name="W", attrs={"attr_def": {"g": coupling_def}})
    types = [Sens, Cell, Act, MapE, W]
    # Recurrent couplings get their own edge type only when their range differs (keeps the default
    # compile, and therefore every reflex-1 result, bit-identical).
    if tuple(cfg.w_range) != tuple(PARAM_RANGE) and cfg.train_bits == 0:
        rec_type = AnalogAttr(tuple(cfg.w_range))
        rec_def = (AttrDefMismatch(attr_type=rec_type, rstd=cfg.mismatch_rstd) if cfg.mismatch_rstd > 0
                   else AttrDef(attr_type=rec_type))
        R = EdgeType(name="R", attrs={"attr_def": {"g": rec_def}})
        types.append(R)
    else:
        R = W
    spec.add_cdg_types(types)

    noise = cfg.noise_std if cfg.noise_std > 0 else None
    if cfg.train_tau:
        spec.add_production_rules([
            ProdRule(W, Sens, Cell, DST, DST.r * DST.mm * EDGE.g * VAR(SRC)),   # sensor -> cell
            ProdRule(W, Sens, Cell, SRC, 0),                                    # sensors have no own dynamics
            ProdRule(MapE, Cell, Act, DST, DST.act(VAR(SRC))),                  # cell -> its output
            ProdRule(MapE, Cell, Cell, SELF, SRC.r * (-VAR(SRC) + SRC.mm * SRC.z), noise_exp=noise),  # leak + bias
            ProdRule(R, Act, Cell, DST, DST.r * DST.mm * EDGE.g * VAR(SRC)),    # recurrent coupling
        ])
        return spec
    spec.add_production_rules([
        ProdRule(W, Sens, Cell, DST, DST.mm * EDGE.g * VAR(SRC)),   # sensor -> cell
        ProdRule(W, Sens, Cell, SRC, 0),                            # sensors have no own dynamics
        ProdRule(MapE, Cell, Act, DST, DST.act(VAR(SRC))),          # cell -> its output
        ProdRule(MapE, Cell, Cell, SELF, -VAR(SRC) + SRC.mm * SRC.z, noise_exp=noise),  # leak + bias
        ProdRule(R, Act, Cell, DST, DST.mm * EDGE.g * VAR(SRC)),    # recurrent coupling
    ])
    return spec


def build_controller(cfg: ControllerConfig = ControllerConfig(), n_sensors: int = 2,
                     sens_names=None) -> CompiledController:
    """Build the controller graph, compile it with Shem, and return it.

    sens_names: names of the sensor inputs (default sensL/sensR for two, sens{i} otherwise);
    the ledge task uses ("cliffL", "cliffR").
    """
    spec = build_spec(cfg)
    Sens, Cell, Act = spec.node_type("Sens"), spec.node_type("Cell"), spec.node_type("Act")
    MapE, W = spec.edge_type("MapE"), spec.edge_type("W")
    try:
        R = spec.edge_type("R")
    except Exception:
        R = W

    rng = np.random.default_rng(cfg.seed)
    mgr = TrainableMgr()
    names = []
    grid = jnp.asarray(dac_grid(cfg.train_bits)) if cfg.train_bits > 0 else None

    def new_param(name, init):
        names.append(name)
        if grid is None:
            return mgr.new_analog(float(init))
        return mgr.new_digital(init_logits(float(init), grid, cfg.logit_sharpness))

    n_cells = 2 + cfg.n_hidden
    cell_names = ["motorL", "motorR"] + [f"hidden{i}" for i in range(cfg.n_hidden)]
    if sens_names is None:
        sens_names = ["sensL", "sensR"][:n_sensors] if n_sensors <= 2 else [f"sens{i}" for i in range(n_sensors)]
    sens_names = list(sens_names)
    assert len(sens_names) == n_sensors, (sens_names, n_sensors)

    graph = CDG()
    sens = [Sens() for _ in range(n_sensors)]
    if cfg.train_tau:
        cells = [Cell(z=new_param(f"z[{cell_names[i]}]", 0.0), mm=1.0, r=new_param(f"r[{cell_names[i]}]", 1.0))
                 for i in range(n_cells)]
    else:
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
            graph.connect(R(g=new_param(f"w[{cell_names[k]}->{cell_names[i]}]",
                                        init_value("w", i))), a, c)

    if cfg.train_bits > 0:
        # Silence Ark's per-attribute "digital trainable with mismatch" warning (expected here).
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            cls = OptCompiler().compile(
                "reflex_ctrl", graph, spec, trainable_mgr=mgr, readout_nodes=cells,
                normalize_weight=False, do_clipping=False, aggregate_args_lines=True,
            )
    else:
        cls = OptCompiler().compile(
        "reflex_ctrl", graph, spec, trainable_mgr=mgr, readout_nodes=cells,
        normalize_weight=False, do_clipping=False, aggregate_args_lines=True,
    )
    model = cls(
        init_trainable=(mgr.get_initial_vals("analog"), [jnp.asarray(v) for v in mgr.get_initial_vals("digital")]),
        is_stochastic=cfg.noise_std > 0,
        solver=Heun(),
    )
    sens_idx = jnp.array([model.node_to_init_state_id(s.name) for s in sens])
    motor_idx = jnp.array([model.node_to_init_state_id(c.name) for c in cells[:2]])
    hidden_idx = jnp.array([model.node_to_init_state_id(c.name) for c in cells[2:]], dtype=int)
    def rng_of(n):
        return (cfg.w_range if n.startswith("w[") else RATE_RANGE if n.startswith("r[")
                else cfg.z_range if n.startswith("z[") else PARAM_RANGE)
    lo = jnp.array([rng_of(n)[0] for n in names], dtype=float)
    hi = jnp.array([rng_of(n)[1] for n in names], dtype=float)
    nominal = None
    if cfg.mismatch_positive and cfg.mismatch_rstd > 0:
        if cfg.train_bits > 0:
            raise ValueError("mismatch_positive is an analog-only option (train_bits must be 0)")
        nominal = nominal_twin(cfg, n_sensors, sens_names).model
    return CompiledController(cls, model, sens_idx, motor_idx, n_cells + n_sensors, names, cfg, hidden_idx, lo, hi, nominal)


def nominal_twin(cfg: ControllerConfig, n_sensors: int = 2, sens_names=None) -> CompiledController:
    """The same circuit compiled with a vanishing mismatch (NOMINAL_RSTD).

    Shem writes every mismatched value as nominal * (1 + rstd * xi) with one xi per
    mismatched attribute, drawn from the instance seed. The twin has the same graph and
    the same mismatched attributes, so its argument vector has the same layout and the
    same xi for a given seed, and equals the nominal values to nine digits. Dividing the
    two argument vectors gives the mismatch factors without touching the compiler.
    """
    from dataclasses import replace
    return build_controller(replace(cfg, mismatch_rstd=NOMINAL_RSTD, mismatch_positive=False), n_sensors, sens_names)


def instance_factors(model: BaseAnalogCkt, twin: BaseAnalogCkt, args_seed, gumbel_temp=1.0, hard_gumbel=False):
    """Mismatch factor of every argument of one instance (1 where there is no mismatch).

    The factors do not depend on the parameters, so they are read with every analog
    parameter set to 1: there the twin's arguments are the nominal values and the ratio
    of the two argument vectors is the factor.
    """
    ones = jnp.ones_like(model.a_trainable)
    a = eqx.tree_at(lambda m: m.a_trainable, model, ones).make_args(jnp.array([]), args_seed, gumbel_temp, hard_gumbel)
    n = eqx.tree_at(lambda m: m.a_trainable, twin, ones).make_args(jnp.array([]), args_seed, gumbel_temp, hard_gumbel)
    safe = jnp.where(jnp.abs(n) > 0, n, 1.0)
    return jnp.where(jnp.abs(n) > 0, a / safe, 1.0)


def fold_args(args, factors):
    """Arguments with every mismatch factor f replaced by |f|: args * sign(f).

    args = nominal * f elementwise, so this is nominal * |f|: the magnitudes of the instance
    are kept and no value changes sign. sign(f) is a constant of the instance, so the
    gradient with respect to the parameters is the ordinary one (also for a parameter at 0).
    """
    return args * jax.lax.stop_gradient(jnp.where(factors < 0, -1.0, 1.0))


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


def effective_params(run_dir):
    """{name: value the rollout actually uses} for a finished analog run.

    params.npz stores the optimiser's raw vector; with ctrl.clip_params the
    rollout clips every parameter to its range first (couplings and biases to
    their ranges, recurrent couplings to ctrl.w_range, rates to RATE_RANGE).
    Runs written before the "effective" key existed are clipped here from
    their config.
    """
    import json
    from pathlib import Path
    run_dir = Path(run_dir)
    d = np.load(run_dir / "params.npz", allow_pickle=True)
    names = [str(n) for n in d["names"]]
    if "effective" in d.files:
        return dict(zip(names, map(float, d["effective"])))
    ctrl = json.loads((run_dir / "config.json").read_text())["ctrl"]
    raw = np.asarray(d["analog"], dtype=float)
    if not ctrl.get("clip_params", False):
        return dict(zip(names, map(float, raw)))
    def rng_of(n):
        return (tuple(ctrl.get("w_range", PARAM_RANGE)) if n.startswith("w[") else RATE_RANGE if n.startswith("r[")
                else tuple(ctrl.get("z_range", PARAM_RANGE)) if n.startswith("z[") else PARAM_RANGE)
    return {n: float(np.clip(v, *rng_of(n))) for n, v in zip(names, raw)}


def quantize_params(params, bits: int, lo: float = PARAM_RANGE[0], hi: float = PARAM_RANGE[1]):
    """Round analog parameters to the grid of a b-bit signed (two's-complement) DAC over [lo, hi].

    The grid has 2**bits levels spaced (hi - lo) / 2**bits apart and includes
    0 (codes -2**(bits-1) .. 2**(bits-1) - 1), so the top level is hi - step.
    Models programming each coupling conductance / bias current through a
    b-bit converter. bits <= 0 returns the parameters unchanged.
    """
    params = jnp.asarray(params)
    if bits <= 0:
        return params
    step = (hi - lo) / 2 ** bits
    code = jnp.clip(jnp.round(params / step), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    return code * step


def dac_grid(bits: int, lo: float = PARAM_RANGE[0], hi: float = PARAM_RANGE[1]) -> list:
    """The levels of quantize_params as a list (ascending, includes 0)."""
    step = (hi - lo) / 2 ** bits
    return [float(k * step) for k in range(-(2 ** (bits - 1)), 2 ** (bits - 1))]


def init_logits(value: float, grid, sharpness: float = 2.0):
    """Logits over the DAC levels that put most probability on the level nearest `value`."""
    grid = jnp.asarray(grid)
    step = float(grid[1] - grid[0])
    return -sharpness * ((grid - value) / step) ** 2


def digital_levels(model: BaseAnalogCkt, bits: int):
    """The grid level each digital trainable currently selects (argmax of its logits): analog parameter vector."""
    grid = jnp.asarray(dac_grid(bits))
    return jnp.asarray([grid[int(jnp.argmax(l))] for l in model.d_trainable])


def with_logits(model: BaseAnalogCkt, logits_list) -> BaseAnalogCkt:
    """A copy of a compiled module with its digital trainables (logit vectors) replaced."""
    if len(logits_list) != len(model.d_trainable):
        raise ValueError(f"expected {len(model.d_trainable)} logit vectors, got {len(logits_list)}")
    return eqx.tree_at(lambda m: m.d_trainable, model, [jnp.asarray(l) for l in logits_list])
