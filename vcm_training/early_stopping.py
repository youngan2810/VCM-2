from dataclasses import asdict, dataclass
import math


@dataclass
class EarlyStopState:
    best_val: float = math.inf
    best_epoch: int = 0
    train_at_best: float = math.inf
    bad_epochs: int = 0
    overfit_epochs: int = 0
    stopped: bool = False
    reason: str = ""


class EarlyStopper:
    """Stops on validation saturation or clear train/validation divergence.

    `min_delta_rel` controls what counts as a *meaningful* improvement for
    patience. Any numerically lower validation loss is still recorded as the
    true best checkpoint, so early stopping never discards a slightly better
    model just because the gain is smaller than min_delta.
    """

    def __init__(
        self,
        min_epochs=10,
        patience=5,
        min_delta_rel=0.002,
        overfit_patience=3,
        overfit_val_rel=0.02,
        overfit_train_rel=0.002,
        state=None,
    ):
        if min_epochs < 1 or patience < 1 or overfit_patience < 1:
            raise ValueError("early-stop epoch/patience settings must be positive")
        self.min_epochs = int(min_epochs)
        self.patience = int(patience)
        self.min_delta_rel = float(min_delta_rel)
        self.overfit_patience = int(overfit_patience)
        self.overfit_val_rel = float(overfit_val_rel)
        self.overfit_train_rel = float(overfit_train_rel)
        self.state = EarlyStopState(**state) if isinstance(state, dict) else EarlyStopState()

    def update(self, epoch: int, train_loss: float, val_loss: float):
        if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
            self.state.stopped = True
            self.state.reason = "non_finite_metric"
            return False, True, self.state.reason

        s = self.state
        previous_best = s.best_val
        first = math.isinf(previous_best)
        threshold = 0.0 if first else max(abs(previous_best) * self.min_delta_rel, 1e-12)
        actual_improved = first or val_loss < previous_best
        meaningful_improved = first or val_loss < previous_best - threshold

        if actual_improved:
            s.best_val = val_loss
            s.best_epoch = int(epoch)
            s.train_at_best = train_loss
            s.overfit_epochs = 0

        if meaningful_improved:
            s.bad_epochs = 0
        else:
            s.bad_epochs += 1
            # Compare against the best that existed before this epoch. If train
            # keeps improving while validation has moved materially away from
            # that best point, count a consecutive divergence epoch.
            train_reference = s.train_at_best if not actual_improved else train_loss
            train_better = train_loss < train_reference * (1.0 - self.overfit_train_rel)
            val_worse = (not first) and val_loss > previous_best * (1.0 + self.overfit_val_rel)
            s.overfit_epochs = s.overfit_epochs + 1 if (train_better and val_worse) else 0

        if epoch >= self.min_epochs:
            if s.overfit_epochs >= self.overfit_patience:
                s.stopped = True
                s.reason = "overfit_divergence"
            elif s.bad_epochs >= self.patience:
                s.stopped = True
                s.reason = "validation_plateau"
        return actual_improved, s.stopped, s.reason

    def state_dict(self):
        return asdict(self.state)
