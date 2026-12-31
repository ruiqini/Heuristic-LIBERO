"""Object and receiver descriptions. Approach waypoints come from skills.program."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Scene:
    part: str
    receiver: str
    radius: int
    margin: int

    # Only optical priors and object/fixture dimensions live here.
    @property
    def shared(self):
        return self.receiver == "disk"

    @property
    def home(self):
        return {"basket": (-150, 0, 260), "slot": (-295, 0, 1175)}.get(
            self.receiver, (-210, 0, 1175)
        )

    @property
    def travel(self):
        return 185 if self.receiver == "basket" else 120


def describe(i):
    return {
        1: Scene("carton", "basket", 43, 91),
        8: Scene("carton", "basket", 34, 91),
        10: Scene("rim", "plate", 51, 75),
        18: Scene("rim", "plate", 51, 75),
        23: Scene("rim", "drawer", 51, 92),
        26: Scene("carton", "bowl", 43, 54),
        35: Scene("spine", "slot", 54, 62),
        38: Scene("knob", "disk", 39, 86),
    }[i]


# Wrist aim, light/dark contrast, static feature scale and noise deadband.
WRIST = {
    1: (80, 94, 2.7),
    8: (80, 96, 2.7),
    10: (61, 99, 2.32),
    18: (61, 99, 2.32),
    26: (75, 89, 2.55),
    35: (74, 100, 2.15),
}
COLOR = {1: "blue", 8: "red", 26: "blue", 35: "dark"}
THRESHOLD = {"basket": 35, "plate": 35, "bowl": 40}
