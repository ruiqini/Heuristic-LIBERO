"""Compile grasp transfers independently of task IDs. Preserve non-transfer actions."""

from dataclasses import dataclass

PHASES = (
    "approach",
    "descend",
    "close",
    "lift",
    "transport",
    "lower",
    "release",
    "withdraw",
)


@dataclass(frozen=True)
class Transfer:
    start: int
    end: int

    def phase(self, k):
        return PHASES[k - self.start] if self.start <= k < self.end else None

    def at(self, name):
        return self.start + PHASES.index(name)

    def retry_gate(self, b, state):
        if state not in ("empty", "lost"):
            return "no_loss_evidence"
        if b.retries:
            return "already_retried"
        if b.lag:
            return "delayed"
        if b.width() > 0.003:
            return "width_conflict"
        k = self.at("lift")
        if k + 3 >= self.end:
            return "no_release"
        reserve = sum(a[-1] for a in b.plan[k + 1 : k + 4])
        if b.cap - b.t < max(101, 66 + reserve + 22):
            return "deadline"
        return "locate"


class Transfers:
    def __init__(self, plan):
        self.blocks = []
        for k in range(len(plan) - 3):
            a, d, c, l = plan[k : k + 4]
            if (a[3], d[3], c[3], l[3]) != (-1, -1, 1, 1):
                continue
            if a[2] - d[2] <= 55 or l[2] - c[2] <= 45:
                continue
            end = min(k + 8, len(plan))
            if (
                k + 6 >= end
                or any(q[3] <= 0 for q in plan[k + 4 : k + 6])
                or plan[k + 6][3] >= 0
            ):
                raise ValueError("unsupported release sequence")
            self.blocks.append(Transfer(k, end))
        self.by_step = {k: t for t in self.blocks for k in range(t.start, t.end)}
        self.starts = [t.start for t in self.blocks]
        self.standalone = (
            len(self.blocks) == 1 and self.starts == [0] and len(plan) == 8
        )

    def phase(self, k):
        t = self.by_step.get(k)
        return t.phase(k) if t else None
