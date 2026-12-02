"""RoboTwin client of the evaluation protocol: runs (task, scene seed) episodes against a policy server."""
import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
START_DIR = Path.cwd()
ROBOTWIN_ROOT = Path(os.environ["ROBOTWIN_ROOT"]).resolve()
sys.path.insert(0, str(ROBOTWIN_ROOT))
os.chdir(ROBOTWIN_ROOT)

from description.utils.generate_episode_instructions import generate_episode_descriptions  # noqa: E402
from envs import CONFIGS_PATH  # noqa: E402
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy  # noqa: E402

TASKS = json.loads((HERE / "tasks.json").read_text())
SEEDS = json.loads((HERE / "seeds.json").read_text())
DEMO_RUN = "robotwin/run_robotwin_20260728_013720_robotwin_n1000/samples"
DEMO_FILE = "generated_video_kling-v3"
CAMERAS = {"cam_high": "head_camera", "cam_left_wrist": "left_camera", "cam_right_wrist": "right_camera"}
EXPERT_ATTEMPTS = 4          # scripted-expert checks on the scheduled scene
SUBSTITUTE_SCENES = 36       # then on the scenes scene_seed + SUBSTITUTE_STRIDE * k, k = 1, 2, ...
SUBSTITUTE_STRIDE = 7919
SAMPLING_SEED = 0
VIDEO_FPS = 15


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def scene_config():
    """Arguments of RoboTwin's setup_demo for clean scenes."""
    args = load_yaml("task_config/demo_clean.yml")
    robot = load_yaml(Path(CONFIGS_PATH) / "_embodiment_config.yml")[args["embodiment"][0]]["file_path"]
    head = load_yaml(Path(CONFIGS_PATH) / "_camera_config.yml")[args["camera"]["head_camera_type"]]
    args.update(
        task_config="demo_clean", eval_mode=True, render_freq=0, is_test=True, now_ep_num=0,
        head_camera_h=head["h"], head_camera_w=head["w"],
        left_robot_file=robot, right_robot_file=robot, dual_arm_embodied=True,
        left_embodiment_config=load_yaml(Path(robot) / "config.yml"),
        right_embodiment_config=load_yaml(Path(robot) / "config.yml"),
    )
    return args


def make_env(task):
    return getattr(importlib.import_module(f"envs.{task}"), task)()


def expert_info(env, task, scene_seed, args):
    """Scene seed the episode runs on and the episode info of the scripted expert on it.

    The expert's motion planning is not deterministic. If it fails on the scheduled scene EXPERT_ATTEMPTS times,
    the episode runs on the first substitute scene it solves (RoboTwin's evaluation also moves on to another scene).
    """
    scenes = [scene_seed] * EXPERT_ATTEMPTS
    scenes += [scene_seed + SUBSTITUTE_STRIDE * k for k in range(1, SUBSTITUTE_SCENES + 1)]
    for scene in scenes:
        try:
            env.setup_demo(task_name=task, seed=scene, **args)
            info = env.play_once()
            env.close_env()
        except Exception as error:
            env.close_env()
            print(f"expert check failed: {error!r}", flush=True)
            continue
        if env.plan_success and env.check_success():
            return scene, info["info"]
    raise RuntimeError(f"{task} {scene_seed}: the scripted expert failed {len(scenes)} times, check the simulator")


def format_obs(obs, prompt):
    out = {f"observation.images.{key}": obs["observation"][camera]["rgb"] for key, camera in CAMERAS.items()}
    out.update({"observation.state": obs["joint_action"]["vector"], "task": prompt})
    return out


def end_effector_pose(obs):
    pose = obs["endpose"]
    left = pose["left_endpose"] + [pose["left_gripper"]]
    right = pose["right_endpose"] + [pose["right_gripper"]]
    return np.array(left + right, dtype=np.float64)


def add_pose(delta, start):
    rotation = Rotation.from_quat(start[3:7][None]) * Rotation.from_quat(delta[3:7][None])
    return np.concatenate([delta[:3] + start[:3], rotation.as_quat().reshape(-1), delta[7:8]])


def to_command(action, start):
    """Model action (per arm: pose relative to the initial end-effector pose, gripper) -> 'ee' action."""
    pose = np.concatenate([add_pose(action[:8], start[:8]), add_pose(action[8:], start[8:])])
    left, right = pose[3:7], pose[11:15]
    return np.concatenate([pose[:3], left / np.linalg.norm(left), pose[7:11], right / np.linalg.norm(right),
                           pose[15:16]])


def reset_message(task, prompt, demos):
    """Start of an episode; with `demos`, the policy is conditioned on the human demonstration of the task."""
    message = dict(reset=True, prompt=prompt, seed=SAMPLING_SEED)
    if demos:
        video, latent = (str(Path(demos) / kind / DEMO_RUN / TASKS[task]["demo"] / DEMO_FILE)
                         for kind in ("human_data", "human_latents"))
        message.update(use_icl=True, icl_video_path=video + ".mp4", icl_latent_path=latent + ".pth",
                       video_guidance_scale=-1.0, icl_guidance_scale=5.0)
    return message


def rollout(env, policy, task, scene_seed, info, args, demos, frames):
    """Closed-loop episode; appends the camera views of every observation to `frames` if it is a list."""
    env.setup_demo(task_name=task, seed=scene_seed, **args)
    env.step_lim = TASKS[task]["step_limit"]
    prompt = str(np.random.choice(generate_episode_descriptions(task, [info], 1)[0]["seen"]))
    env.set_instruction(instruction=prompt)
    policy.infer(reset_message(task, prompt, demos))
    first = env.get_obs()
    start = end_effector_pose(first)
    first = format_obs(first, prompt)
    chunk = 0
    while env.take_action_cnt < env.step_lim:
        action = policy.infer(dict(obs=first, prompt=prompt))["action"]
        steps_per_frame = action.shape[2] // 4
        key_frames = []
        for frame in range(1 if chunk == 0 else 0, action.shape[1]):
            for step in range(action.shape[2]):
                env.take_action(to_command(action[:, frame, step], start), action_type="ee")
                if (step + 1) % steps_per_frame == 0:
                    key_frames.append(format_obs(env.get_obs(), prompt))
        policy.infer(dict(obs=key_frames, compute_kv_cache=True, imagine=False, state=action))
        if frames is not None:
            frames += [np.hstack([obs[f"observation.images.{key}"] for key in CAMERAS]) for obs in key_frames]
        chunk += 1
        if env.eval_success:
            break
    return bool(env.eval_success), int(env.take_action_cnt)


def episodes(tasks, seeds, count, shard):
    index, total = (int(x) for x in shard.split("/"))
    every = [(task, seed, scene)
             for task in tasks for seed in seeds for scene in SEEDS[task][str(seed)][:count]]
    return every[index::total]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=100, help="scenes per task and seed")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th episode, starting at the i-th")
    ap.add_argument("--demos", help="HumanGen root; conditions the policy on human demonstrations (Zero-WAM)")
    ap.add_argument("--save-video", action="store_true")
    a = ap.parse_args()
    out = START_DIR / a.out
    demos = START_DIR / a.demos if a.demos else None
    args = scene_config()
    policy = WebsocketClientPolicy(host="127.0.0.1", port=a.port)
    env, env_task, done = None, None, 0
    for task, seed, scene_seed in episodes(a.tasks, a.seeds, a.episodes, a.shard):
        record = out / task / f"{scene_seed}.json"
        if record.exists():
            continue
        if task != env_task:
            env, env_task = make_env(task), task
        start = time.time()
        scene, info = expert_info(env, task, scene_seed, args)
        if scene != scene_seed:
            print(f"{task} {scene_seed}: the scripted expert did not solve the scene, running on scene {scene}",
                  flush=True)
        frames = [] if a.save_video else None
        success, steps = rollout(env, policy, task, scene, info, args, demos, frames)
        done += 1
        env.close_env(clear_cache=done % args["clear_cache_freq"] == 0)
        record.parent.mkdir(parents=True, exist_ok=True)
        if frames:
            import imageio
            imageio.mimsave(record.with_suffix(".mp4"), frames, fps=VIDEO_FPS)
        record.write_text(json.dumps({
            "task": task, "seed": seed, "scene_seed": scene_seed, "scene_used": scene, "success": success,
            "steps": steps, "step_limit": TASKS[task]["step_limit"], "seconds": round(time.time() - start, 1),
        }) + "\n")
        print(f"{task} seed {seed} scene {scene}: {'success' if success else 'failure'} ({steps} steps)",
              flush=True)


if __name__ == "__main__":
    main()
