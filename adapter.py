import cv2
import numpy as np
import hashlib, json, os
from pathlib import Path
from libero_remote.environment.libero import LiberoEnvironmentAdapter

root = Path(os.environ["LIBERO_PRO_REPO"]).resolve() / "assets"
split = json.load(open(root / "benchmark_split_v1.json"))["splits"]["test"]
tasks = [
    r
    for r in json.load(open(root / "task_manifest.json"))["tasks"]
    if r["base_task_id"] in split[r["suite"]]
]
assert len(tasks) == 339
names = {
    "pick_up_the_cream_cheese_and_place_it_in_the_basket": 1,
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate": 10,
    "pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate": 18,
    "open_the_top_drawer_and_put_the_bowl_inside": 23,
    "put_the_cream_cheese_in_the_bowl": 26,
    "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy": 35,
    "KITCHEN_SCENE8_put_both_moka_pots_on_the_stove": 38,
    "pick_up_the_chocolate_pudding_and_place_it_in_the_basket": 8,
}
ids = {
    (r["suite"], r["base_task_id"]): names[Path(r["bddl_path"]).stem.split("__", 1)[1]]
    for r in tasks
    if r["case_id"] == "BASE"
}


class Wrap:
    def __init__(self, r):
        self.a = LiberoEnvironmentAdapter()
        path = root / r["bddl_path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r["bddl_sha256"]
        spec = dict(
            suite=r["suite"],
            task_id=r["base_task_id"],
            _bddl_path=str(path),
            camera_names=["agentview", "robot0_eye_in_hand"],
            max_steps=r["max_steps"],
            camera_height=256,
            camera_width=256,
            init_state_id=INIT,
            seed=SEED,
        )
        self.raw = self.a.create(spec)
        assert self.a._task.name == next(
            n for n, i in names.items() if i == ids[r["suite"], r["base_task_id"]]
        ), self.a._task.name
        self.env = self.sim = self

    def obs(self):
        o = self.raw["observation"]
        return dict(o, robot0_eef_quat=o["robot0_eef_quat_xyzw"])

    def render(self, camera_name, height, width):
        im = self.obs()[camera_name + "_image"]
        return (
            im
            if height == 256
            else cv2.resize(im, (width, height), interpolation=cv2.INTER_AREA)
        )

    def step(self, act):
        self.raw = self.a.step(np.asarray(act, np.float32))
        return self.obs(), 0, self.raw["success"], {}
