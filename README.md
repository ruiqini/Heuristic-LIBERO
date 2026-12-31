# Heuristic-LIBERO

**Can a robot pick up a 90 mm book with an 80 mm gripper?** Push it to the edge of the table, check the overhang with the wrist camera, and pinch the exposed 30 mm edge. This worked only twice in twelve trials. It is also our favorite example of what changing a few lines of a controller can do.

[Watch the 24-second demo](https://github.com/ruiqini/Heuristic-LIBERO/raw/refs/heads/main/demo.mp4) · [Grasp planner](controller/staging.py) · [Episode results](results/episodes.csv)

![The book at the edge, a sideways grasp and the final insertion](sequence.jpg)

We used a coding agent to inspect simulation failures, edit Python rules and test the changes. The resulting policy runs without a neural network or LLM. We call the development loop *heuristic learning*.

## What we measured

**3,590 successes in 3,972 episodes (90.38%)** in a local [LIBERO-Pro 2.0](https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0) evaluation. We tuned on the same eight tasks and perturbation families, froze the controller and drew twelve fresh seeds. This measures robustness on familiar tasks. It is an unofficial result and does not measure transfer to unseen tasks.

Each seed covers all 331 shifted test scenarios. We excluded the eight unperturbed BASE entries. Each scenario uses 12 distinct initial state IDs drawn from 50. Previously seen initial states can recur across evaluation batches.

| Subset | Successes | Episodes |
| --- | ---: | ---: |
| Static | 1,873 | 2,064 |
| Runtime | 1,717 | 1,908 |
| Total | 3,590 | 3,972 |

Eight seeds cleared 90%. The range was 285 to 308 successes out of 331. A bootstrap over seeds gave a 95% interval of 89.35% to 91.26% for the mean.

### Three cases that used to score zero

| Scenario | Previous policy | Released policy | What changed |
| --- | ---: | ---: | --- |
| Cream cheese, S03 | 0/12 | 12/12 | Push clear of a raised bowl, then localize again |
| Cream cheese, S05 | 0/12 | 8/12 | Tilt the hand away from a partition |
| Book, S06 | 0/12 | 2/12 | Use the table edge for a side grasp |

We compared identical seeds, initial states and perturbations. The other 3,936 episodes had identical actions. The book is still fragile. Seven attempts passed the post-lift gripper-width check and five of those failed later. Finger spacing alone cannot tell us how the book moved in the hand.

The video shows selected successes at accelerated speed. Extra camera angles were rendered for presentation only. In video order, the seeds are 1493213156, 1241290883 and 204524709.

## Run it

Python 3.11 can summarize the included CSV with no simulator or external packages.

```sh
python evaluate.py
python evaluate.py --task 35 --case S06
```

For live rollouts, use a Linux environment with the [upstream simulator and evaluation assets](https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0/blob/main/docs/remote-evaluation-guide.md) installed. The checkout should contain `libero_remote/`, `simulator-source/` and `assets/task_manifest.json`. Set up the upstream LIBERO configuration first. The requirements here cover controller dependencies only.

```sh
python -m pip install -r requirements.txt
export LIBERO_PRO_REPO=/absolute/path/to/LIBERO-Pro2.0
export LIBERO_PRO_ROOT="$LIBERO_PRO_REPO/simulator-source"
export PYTHONPATH="$LIBERO_PRO_REPO:$LIBERO_PRO_ROOT:$PYTHONPATH"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python evaluate.py --run --task 35 --case S06 --seed 1493213156
python evaluate.py --run --task 26 --case S05 --seed 1241290883
```

Omitting filters with `--run` schedules all 3,972 episodes sequentially. The adapter uses the upstream local environment interface, including private attributes that may change. Our task manifest SHA-256 starts with `989f61c5d178c499`. Simulator, renderer and dependency changes can affect action hashes.

## How the policy works

1. [bridge.py](controller/bridge.py) supplies the instruction, external RGB (256 px), wrist RGB (160 px), end-effector position and quaternion, finger positions and termination feedback. We verified 991,568 actions by replaying these restricted inputs.
2. [skills.py](controller/skills.py) parses language and defines task-specific waypoints. [vision.py](controller/vision.py) matches image patches and estimates offsets using calibrated projections. The NPZ files contain visual templates, context and calibration data.
3. [staging.py](controller/staging.py) checks gripper span and clearance for the book and cream cheese skills. It selects direct pickup, a push followed by another visual estimate, or an edge grasp.
4. [agent.py](controller/agent.py) coordinates feedback and recovery. The policy uses hand-tuned geometry, timing and thresholds. It does not look up initial states or replay stored action trajectories.

We used simulator state for offline failure analysis during development. At runtime, the evaluator uses scenario IDs and seeds to create episodes. Those identifiers and ground-truth object poses are excluded from the policy interface. The CSV stores an action digest for verification, not action sequences.

## Credits

Built with [LIBERO-Pro 2.0](https://github.com/LIBERO-Pro-Team/LIBERO-Pro2.0) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). The simulator and its asset bundles are installed separately. See [upstream notices](notices/).
