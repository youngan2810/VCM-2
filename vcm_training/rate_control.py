import math
import random
from dataclasses import dataclass

QP_MIN = 0
QP_MAX = 63
QP_OFFSETS = (0, 8, 0, 4, 0, 4, 0, 4)
INDEX_MAP = (0, 1, 0, 2, 0, 2, 0, 2)
DISTORTION_WEIGHTS = (0.5, 1.2, 0.5, 0.9)


@dataclass(frozen=True)
class LambdaSchedule:
    """Geometric QP -> lambda mapping for one variable-rate model."""

    lambda_min: float = 1.0
    lambda_max: float = 64.0
    qp_min: int = QP_MIN
    qp_max: int = QP_MAX

    def __post_init__(self):
        if self.lambda_min <= 0 or self.lambda_max <= 0:
            raise ValueError("lambda_min/lambda_max must be positive")
        if self.lambda_max < self.lambda_min:
            raise ValueError("lambda_max must be >= lambda_min")
        if self.qp_max <= self.qp_min:
            raise ValueError("qp_max must be > qp_min")

    def __call__(self, qp: int) -> float:
        if not self.qp_min <= qp <= self.qp_max:
            raise ValueError(f"QP must be in [{self.qp_min}, {self.qp_max}]")
        t = (qp - self.qp_min) / (self.qp_max - self.qp_min)
        return self.lambda_min * (self.lambda_max / self.lambda_min) ** t

    def landmarks(self, qps=(0, 21, 42, 63)):
        return {int(qp): self(int(qp)) for qp in qps}


def sample_base_qp(rng: random.Random | None = None) -> int:
    rng = rng or random
    return rng.randint(QP_MIN, QP_MAX)


def hierarchical_qps(video_model, base_qp: int, p_frames: int = 5):
    """QP offsets aligned with DCVC-RT's 8-picture hierarchical schedule.

    Picture position 0 is the I/reference frame. Loss-bearing P frames start at
    position 1, therefore p-frame #1 uses +8, #2 uses +0, #3 uses +4, ...
    """
    if p_frames <= 0 or p_frames > 7:
        raise ValueError("p_frames must be in 1..7")
    return tuple(
        int(video_model.shift_qp(base_qp, INDEX_MAP[pos % 8]))
        for pos in range(1, p_frames + 1)
    )


def hierarchical_distortion_weights(p_frames: int = 5):
    if p_frames <= 0:
        raise ValueError("p_frames must be positive")
    return tuple(DISTORTION_WEIGHTS[i % len(DISTORTION_WEIGHTS)] for i in range(p_frames))


def validate_qp_tables(video_model, qps):
    max_qp = max(int(qp) for qp in qps)
    for name in ("q_encoder", "q_decoder", "q_feature", "q_recon"):
        table = getattr(video_model, name, None)
        if table is None:
            raise AttributeError(f"DCVC-RT model is missing {name}")
        if max_qp >= table.shape[0]:
            raise ValueError(
                f"Hierarchical QP {max_qp} exceeds {name} table size {table.shape[0]}"
            )


def schedule_self_check(schedule: LambdaSchedule):
    values = [schedule(qp) for qp in range(schedule.qp_min, schedule.qp_max + 1)]
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise AssertionError("Lambda schedule contains invalid values")
    if not all(a <= b for a, b in zip(values, values[1:])):
        raise AssertionError("Lambda schedule must be monotonic")
    return True
