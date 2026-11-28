"""Run configuration: everything that affects a result, as frozen dataclasses.

A RunConfig round-trips through JSON (config.json in every run directory),
accepts dotted overrides from the command line ("train.steps=300"), and has
one content hash (`config_hash`) that ignores only `name` and `params_from`.
"""

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Optional

from .tasks import BumpTask, LedgeTask, WallAvoidTask


@dataclass(frozen=True)
class HardwareCfg:
    mismatch_rstd: float = 0.05   # relative std of device mismatch (0 = ideal)
    noise_std: float = 0.0        # transient noise std on each cell (0 = none; > 0 makes rollouts SDEs)
    positive: bool = False        # fold every mismatch factor to its absolute value: same magnitudes, no sign flips (diagnosis of large mismatch)


@dataclass(frozen=True)
class CtrlCfg:
    n_hidden: int = 0
    init: str = "random"          # "random", "turn_away" (the hand wall reflex) or "hand" (a HandCfg design, ledge task)
    init_scale: float = 0.1
    turn_away_gain: float = 2.0
    quant_bits: int = 0           # > 0: round the parameters to a b-bit DAC grid over PARAM_RANGE before evaluation
    train_bits: int = 0           # > 0: train b-bit digital parameters with Shem's Gumbel-softmax (levels read out at the end)
    clip_params: bool = False     # straight-through clip of every trainable to its attribute range (ledge task: on)
    w_range: tuple = (-10.0, 10.0)   # range of the recurrent couplings (ledge task: (-5, 5))
    train_tau: bool = False       # train each cell's time constant (rate r = tau_0 / tau_i in [0.25, 4]) along with the couplings
    z_range: tuple = (-10.0, 10.0)   # clip range of the cell biases with clip_params ((0, 0) = bias-free circuit)


@dataclass(frozen=True)
class RobotCfg:
    sensor_angles: tuple = (0.5, -0.5)   # proximity sensors (rad); () for the table
    cliff_sensors: tuple = ()            # downward cliff sensors, body-frame (forward, lateral) spots (m)
    cliff_len: float = 0.01
    bump_sensors: tuple = ()             # bumpers, body-frame (forward, lateral) rim points (m); reflex 3
    bump_len: float = 0.01
    wheel_gain: tuple = (1.0, 1.0)       # (left, right) wheel-speed multipliers: plant asymmetry for robustness checks


@dataclass(frozen=True)
class HandCfg:
    """Hand-designed analog ledge reflexes (ctrl.init = "hand"; design section 2.2) and digital baselines."""
    kind: str = "a1"              # a0 (tau-only map), a0w (motor-cell latch), a1 (hidden-cell latch)
    g0: float = 10.0              # fast stop: cliff -> both motors, -g0
    kt0: float = 0.0              # turn-away term on the direct couplings
    w_hh: float = 0.85            # a1: hidden self-coupling (the timer's pole)
    G: float = 4.0                # a1: cliff -> hidden pump
    A: float = 5.0                # a1: hidden -> right motor (strong reverse drive)
    B: float = 1.3                # a1: hidden -> left motor (weak reverse drive)
    z_h: float = 0.0              # a1: bias of the hidden latch cell (shifts the latch threshold; 0 in the original design)
    w_LL: float = 0.0             # a0w: motor self-couplings
    w_RR: float = 0.0
    k_r: float = 4.0              # digital memoryless (D0)
    k_t: float = 1.0
    T_rev: float = 1.0            # digital timer (D1)
    T_turn: float = 1.6


@dataclass(frozen=True)
class TrainCfg:
    steps: int = 300              # 0 = no training (evaluate the initial circuit)
    batch: int = 32
    lr: float = 0.05
    clip: float = 10.0            # global-norm gradient clip (guards against barrier spikes)
    gumbel_temp_start: float = 1.0   # Gumbel-softmax temperature schedule for train_bits > 0 (geometric)
    gumbel_temp_end: float = 0.1
    hard_from: float = 1.0           # fraction of the steps after which few-bit training uses hard (straight-through) sampling
    warm_sharpness: float = 8.0      # logit sharpness when few-bit logits are initialised from params_from
    finetune: bool = False           # with params_from: continue training from the loaded parameters (two-stage training)
    batch_offset: int = 0            # added to the step index that draws training batches (stage 2 uses stage 1's step count, so no batch is replayed)


@dataclass(frozen=True)
class SimCfg:
    duration: float = 12.0
    dt: float = 0.05
    tau: float = 0.2
    n_save: int = 121


@dataclass(frozen=True)
class EvalCfg:
    eval_set: str = "wall_avoid_v1"      # name of a committed evaluation set (reflexbot/evalsets/)
    n_inst: Optional[int] = None         # use only the first n hardware instances (tests)
    n_pose: Optional[int] = None         # use only the first n start poses (tests)
    save_trajectories: int = 8           # rollouts of instance 0 saved for plots/videos
    score_points: int = 0                # > 0: judge every rollout on this many equally spaced saved points (a common
                                         # time grid for controllers saved at different rates); 0 = all saved points


@dataclass(frozen=True)
class MLPCfg:
    hidden: int = 16              # hidden units of the memoryless digital map (method "mlp", baseline B3)
    init_scale: float = 0.5       # weight scale at initialisation


@dataclass(frozen=True)
class SampledCfg:
    """The sampled digital recurrent controller (method "sampled", baseline B4)."""
    hidden: int = 4               # discrete-time cells
    period: float = 0.05          # control period (s); a multiple of the save interval
    tau: float = 0.2              # cell time constant (s), as the analog circuit's
    adc_bits: int = 8             # sensor converter bits (0 = continuous)
    dac_bits: int = 8             # wheel-command converter bits (0 = continuous)
    weight_bits: int = 8          # stored weight bits (0 = continuous)
    weight_range: float = 4.0     # weights live in [-weight_range, weight_range]
    init_scale: float = 0.5


@dataclass(frozen=True)
class RunConfig:
    name: str = ""
    method: str = "analog"               # analog | mlp (trained memoryless map) | sampled (digital RNN) | digital_turn_away | digital_cliff_memoryless | digital_cliff_timer
    task_name: str = "wall_avoid"        # "wall_avoid" (reflex 1), "ledge" (reflex 2) or "bump" (reflex 3, bump section)
    seed: int = 0                        # initial parameters, training batches, training hardware draws
    hand_gain: float = 2.0               # gain of the digital turn-away policy (method digital_turn_away)
    ctrl: CtrlCfg = CtrlCfg()
    robot: RobotCfg = RobotCfg()
    hand: HandCfg = HandCfg()
    mlp: MLPCfg = MLPCfg()
    sampled: SampledCfg = SampledCfg()
    train_hw: HardwareCfg = HardwareCfg()
    eval_hw: HardwareCfg = HardwareCfg()
    task: WallAvoidTask = WallAvoidTask()
    ledge: LedgeTask = LedgeTask()
    bump: BumpTask = BumpTask()
    train: TrainCfg = TrainCfg()
    sim: SimCfg = SimCfg()
    eval: EvalCfg = EvalCfg()
    params_from: Optional[str] = None    # params.npz of another run: skip training, inject these
    video: bool = False                  # render video.mp4/.gif of the evaluation rollouts

    @property
    def config_hash(self) -> str:
        d = self.to_dict()
        d.pop("name")
        if not self.train.finetune:      # evaluating loaded parameters: the hash is the build's; fine-tuning: the start matters
            d.pop("params_from")
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        return _from_dict(cls, d)

    def with_overrides(self, overrides) -> "RunConfig":
        """Apply ["train.steps=300", "task.loss=barrier", ...] (typed by the target field)."""
        d = self.to_dict()
        for ov in overrides:
            key, _, raw = ov.partition("=")
            if not _ or not key:
                raise ValueError(f"override must look like a.b=value, got {ov!r}")
            _set_path(cls_of_path(type(self), key.split(".")), d, key.split("."), raw)
        return self.from_dict(d)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path) -> "RunConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))


RETIRED_FIELDS = {"LedgeTask": {"reonset_margin"}}   # removed fields that older config.json files still carry


def _from_dict(cls, d):
    if not is_dataclass(cls):
        return d
    known = {f.name: f for f in fields(cls)}
    unknown = set(d) - set(known) - RETIRED_FIELDS.get(cls.__name__, set())
    if unknown:
        raise ValueError(f"unknown field(s) for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, f in known.items():
        if name in d:
            v = d[name]
            if is_dataclass(f.type):
                v = _from_dict(f.type, v)
            elif f.type is tuple and isinstance(v, list):      # JSON lists -> tuples (frozen dataclasses are hashed)
                v = tuple(tuple(x) if isinstance(x, list) else x for x in v)
            kwargs[name] = v
    return cls(**kwargs)


def cls_of_path(cls, path):
    """The field object at a dotted path, for typed overrides."""
    f = None
    for part in path:
        known = {ff.name: ff for ff in fields(cls)}
        if part not in known:
            raise ValueError(f"unknown field {'.'.join(path)!r} for {cls.__name__}")
        f = known[part]
        cls = f.type if is_dataclass(f.type) else None
    return f


def _coerce(field_obj, raw: str):
    t = field_obj.type
    if t == Optional[int] or t == Optional[str]:      # == not is: typing aliases are not always the same object
        if raw.lower() in ("none", "null", ""):
            return None
        t = int if t == Optional[int] else str
    if t is bool:
        if raw.lower() in ("true", "1", "yes"): return True
        if raw.lower() in ("false", "0", "no"): return False
        raise ValueError(f"bad bool {raw!r}")
    if t is int:
        return int(raw)
    if t is float:
        return float(raw)
    if t is str:
        return raw
    if t is tuple:      # "0.3,0.6" -> (0.3, 0.6); "" -> (); "(0.04,0.08),(0.04,-0.08)" -> pairs
        raw = raw.strip()
        if raw in ("", "()"):
            return ()
        if "(" in raw:
            pairs = [p.strip(" ()") for p in raw.replace("),(", ")|(").split("|")]
            return tuple(tuple(float(x) for x in p.split(",")) for p in pairs)
        return tuple(float(x) for x in raw.split(","))
    raise ValueError(f"cannot override field {field_obj.name} of type {t}")


def _set_path(field_obj, d, path, raw):
    for part in path[:-1]:
        d = d[part]
    if is_dataclass(field_obj.type):
        raise ValueError(f"cannot override a whole section {'.'.join(path)!r}")
    d[path[-1]] = _coerce(field_obj, raw)
