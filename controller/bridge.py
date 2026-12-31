import dwell
import agent, skills, control, numpy as np


def play(e, o, text, mode="", fault=None):
    if mode:
        raise ValueError("Ablation modes require the research build")

    def proprio(obs):
        return {
            k: obs[k].copy()
            for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
        }

    def rgb(wrist):
        n = 160 if wrist else 256
        camera = "robot0_eye_in_hand" if wrist else "agentview"
        return np.ascontiguousarray(
            e.env.sim.render(camera_name=camera, height=n, width=n)[::-1, :, :3]
        )

    def send(act):
        obs, _, done, _ = e.step(act)
        return proprio(obs), bool(done)

    return control_episode(text, proprio(o), rgb, send, fault)


def control_episode(text, o, rgb, send, fault=None):
    watch = control.Watch()
    filt = control.Innovation()
    i = skills.task(text)
    feedback = control.Feedback(i, o["robot0_eef_pos"] * 1000)

    def read(w=False):
        if w == "width":
            g = o["robot0_gripper_qpos"]
            return float(abs(g[0] - g[1]))
        if w == "pos":
            return o["robot0_eef_pos"] * 1000 - feedback.bias
        return rgb(bool(w))

    def step(a):
        nonlocal o
        pos = feedback.estimate(o["robot0_eef_pos"])
        act = skills.control(pos, o["robot0_eef_quat"], a)
        if fault:
            fault(bot.t, act)
        if not feedback.delay:
            watch.update(bot, o["robot0_eef_pos"] * 1000, a, act)
        uncertain = "wrist_uncertain" in bot.events
        if (
            (feedback.delay or uncertain)
            and a[3] < 0
            and 2 < pos[2] * 1000 - a[2] < 95
            and np.linalg.norm(act[:2]) < 0.32
        ):
            rate = control.RATE if len(bot.plan) > 9 else 0.43
            act[2] = max(-rate if feedback.delay else -0.55, act[2])
        if (
            not feedback.delay
            and not uncertain
            and not getattr(bot, "releasing_contact", False)
        ):
            filt.update(bot, pos * 1000, a, act)
        bot.lag = feedback.delay if len(bot.plan) > 9 else 0
        dwell.cautious(bot, a, pos, act)
        if (
            filt.count >= 2
            and a[3] > 0
            and a[2] - pos[2] * 1000 > 60
            and bot.monitor.state == "held"
            and not bot.obstacle
            and len(bot.loop.starts) > 1
        ):
            bot.damp_rotation = True
        if getattr(bot, "damp_rotation", False):
            act[3:6] *= 0.1
        if getattr(bot, "quick", False) and not feedback.delay:
            act[:3] = np.clip((np.array(a[:3]) - pos * 1000) * 0.025, -1.0, 1.0)
        feedback.update(act)
        o, done = send(act)
        return done

    bot = agent.Agent(i, read, step)
    ok, t, views, retries = bot.execute()
    return dict(
        success=ok,
        steps=t,
        views=views + 1,
        retries=retries,
        pred=bot.i,
        events=bot.events,
    )
