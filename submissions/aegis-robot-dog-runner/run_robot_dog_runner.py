from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

try:
    import imageio.v2 as imageio
    import mujoco
except ImportError as exc:
    raise SystemExit(
        "Missing demo dependency. Install with:\n"
        "  python3 -m pip install -r requirements.txt\n\n"
        f"Original error: {exc}"
    ) from exc


ROOT = Path(__file__).resolve().parents[2]
PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_URDF = ROOT / "assets" / "Aegis" / "urdf" / "Aegis_mujoco.urdf"
DEFAULT_OUTPUT = PROJECT_DIR / "demo.mp4"
DEFAULT_TRAJECTORY = PROJECT_DIR / "trajectory.json"

LEGS = ("FL", "FR", "RR", "RL")
TROT_PHASE = {"FL": 0.0, "RR": 0.0, "FR": math.pi, "RL": math.pi}


def smoothstep(edge0: float, edge1: float, value: float) -> float:
    if value <= edge0:
        return 0.0
    if value >= edge1:
        return 1.0
    x = (value - edge0) / (edge1 - edge0)
    return x * x * (3.0 - 2.0 * x)


def ensure_mujoco_urdf(source_urdf: Path, output_urdf: Path) -> Path:
    if output_urdf.exists():
        return output_urdf

    text = source_urdf.read_text(encoding="utf-8")
    text = re.sub(r'filename="\.\./meshes/([^"]+)"', r'filename="\1"', text)
    if "<mujoco>" not in text:
        text = text.replace(
            '<robot\n  name="Aegis">',
            '<robot\n  name="Aegis">\n  <mujoco>\n'
            '    <compiler meshdir="../meshes" discardvisual="false"/>\n'
            "  </mujoco>\n",
        )
    output_urdf.parent.mkdir(parents=True, exist_ok=True)
    output_urdf.write_text(text, encoding="utf-8")
    return output_urdf


def build_model(urdf_path: Path) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(urdf_path))
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.option.timestep = 0.002
    spec.option.gravity = [0.0, 0.0, -9.81]

    base = spec.body("BASE_LINK")
    if base is None:
        raise ValueError("Missing BASE_LINK body in Aegis URDF")
    base.add_freejoint(name="floating_base_joint")

    world = spec.worldbody
    world.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        rgba=[0.02, 0.025, 0.03, 1],
    )
    world.add_geom(
        name="runway",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.004],
        size=[1.45, 0.28, 0.004],
        rgba=[0.05, 0.10, 0.12, 1],
    )
    for index, x_pos in enumerate(np.linspace(-1.25, 1.25, 6)):
        world.add_geom(
            name=f"stride_marker_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[float(x_pos), -0.31, 0.01],
            size=[0.012, 0.07, 0.004],
            rgba=[0.18, 0.95, 0.48, 0.7],
        )
    world.add_geom(
        name="start_pad",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-1.25, 0, 0.012],
        size=[0.08, 0.24, 0.006],
        rgba=[0.14, 0.35, 1.00, 0.72],
    )
    world.add_geom(
        name="finish_pad",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[1.25, 0, 0.014],
        size=[0.08, 0.24, 0.007],
        rgba=[0.25, 1.00, 0.45, 0.82],
    )
    world.add_light(pos=[0.0, -1.2, 2.4], dir=[0.0, 0.35, -1.0], diffuse=[1.0, 1.0, 1.0])
    world.add_light(pos=[-1.1, 0.9, 1.6], dir=[0.4, -0.3, -1.0], diffuse=[0.45, 0.55, 0.65])
    return spec.compile()


def style_model_for_video(model: mujoco.MjModel) -> None:
    body_shell = np.array([0.88, 0.95, 1.00, 1.0], dtype=np.float32)
    hip_shell = np.array([0.20, 1.00, 0.45, 1.0], dtype=np.float32)
    leg_shell = np.array([0.16, 0.22, 0.26, 1.0], dtype=np.float32)
    foot_shell = np.array([0.02, 0.03, 0.035, 1.0], dtype=np.float32)

    protected = {"floor", "runway", "start_pad", "finish_pad"}
    for index in range(6):
        protected.add(f"stride_marker_{index}")

    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if name in protected:
            continue

        if model.geom_group[geom_id] == 0:
            model.geom_rgba[geom_id] = [0.0, 0.0, 0.0, 0.0]
            continue

        body_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_id])
        ) or ""
        if body_name == "BASE_LINK":
            model.geom_rgba[geom_id] = body_shell
        elif "ABAD" in body_name or "HIP" in body_name:
            model.geom_rgba[geom_id] = hip_shell
        elif "FOOT" in body_name:
            model.geom_rgba[geom_id] = foot_shell
        else:
            model.geom_rgba[geom_id] = leg_shell


def joint_qpos_addr(model: mujoco.MjModel, joint_name: str) -> int | None:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        return None
    return int(model.jnt_qposadr[joint_id])


def set_joint(model: mujoco.MjModel, data: mujoco.MjData, joint_name: str, value: float) -> None:
    qpos_addr = joint_qpos_addr(model, joint_name)
    if qpos_addr is None:
        return
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if model.jnt_limited[joint_id]:
        low, high = model.jnt_range[joint_id]
        value = float(np.clip(value, low, high))
    data.qpos[qpos_addr] = value


def lap_progress(time_s: float, duration_s: float) -> tuple[float, int, float]:
    lap_duration = 10.0
    lap_index = min(int(time_s // lap_duration), max(0, int(duration_s // lap_duration) - 1))
    lap_time = time_s - lap_index * lap_duration
    progress = smoothstep(0.5, lap_duration - 0.8, lap_time)
    return progress, lap_index, lap_time


def apply_running_pose(model: mujoco.MjModel, data: mujoco.MjData, time_s: float, duration_s: float) -> None:
    progress, lap_index, _ = lap_progress(time_s, duration_s)
    direction = 1.0 if lap_index % 2 == 0 else -1.0
    start_x = -1.18 * direction
    end_x = 1.18 * direction
    x_pos = start_x + (end_x - start_x) * progress

    gait = 2.0 * math.pi * 2.55 * time_s
    settle = smoothstep(0.0, 0.9, time_s)
    lateral = 0.035 * math.sin(2.0 * math.pi * 0.45 * time_s)
    bounce = 0.018 * math.sin(gait * 2.0)
    yaw = 0.035 * math.sin(2.0 * math.pi * 0.35 * time_s)
    if direction < 0:
        yaw += math.pi

    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.qpos[0] = x_pos
    data.qpos[1] = lateral
    data.qpos[2] = 0.34 + settle * bounce
    data.qpos[3:7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]

    for leg in LEGS:
        phase = TROT_PHASE[leg]
        stride = math.sin(gait + phase)
        stance = math.cos(gait + phase)
        lift = max(0.0, stride)
        side_sign = -1.0 if leg.endswith("L") else 1.0

        set_joint(model, data, f"{leg}_ABAD_JOINT", settle * side_sign * (0.06 + 0.055 * stance))
        set_joint(model, data, f"{leg}_HIP_JOINT", 0.54 + settle * (0.42 * stride + 0.07 * direction))
        set_joint(model, data, f"{leg}_KNEE_JOINT", -1.15 + settle * (0.52 * lift - 0.08 * max(0.0, -stride)))

    mujoco.mj_forward(model, data)


def update_camera(model: mujoco.MjModel, data: mujoco.MjData, camera: mujoco.MjvCamera, time_s: float) -> None:
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "BASE_LINK")
    lookat = data.xpos[base_id].copy() if base_id >= 0 else np.array([0.0, 0.0, 0.25])
    lookat[2] = 0.21

    _, lap_index, _ = lap_progress(time_s, 30.0)
    direction = 1.0 if lap_index % 2 == 0 else -1.0

    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = lookat
    camera.distance = 1.55
    camera.azimuth = 135.0 if direction > 0 else -45.0
    camera.azimuth += 5.0 * math.sin(0.35 * time_s)
    camera.elevation = -18.0 + 2.0 * math.sin(0.2 * time_s)


def body_position(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> list[float]:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Missing body in model: {body_name}")
    return data.xpos[body_id].copy().round(5).tolist()


def display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def run_demo(
    *,
    urdf_path: Path,
    video_path: Path,
    trajectory_path: Path,
    duration_s: float,
    fps: int,
    width: int,
    height: int,
) -> dict:
    source_urdf = urdf_path
    if urdf_path.name == "Aegis_mujoco.urdf" and not urdf_path.exists():
        source_urdf = urdf_path.with_name("Aegis.urdf")
    if source_urdf.name == "Aegis.urdf":
        urdf_path = ensure_mujoco_urdf(source_urdf, urdf_path)

    model = build_model(urdf_path)
    style_model_for_video(model)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, width=width, height=height)
    camera = mujoco.MjvCamera()

    video_path = video_path.resolve()
    trajectory_path = trajectory_path.resolve()
    video_path.parent.mkdir(parents=True, exist_ok=True)
    trajectory_path.parent.mkdir(parents=True, exist_ok=True)

    frame_count = 0
    trajectory: list[dict] = []
    total_frames = int(duration_s * fps)

    try:
        with imageio.get_writer(video_path, fps=fps, codec="libx264") as writer:
            for frame_idx in range(total_frames):
                time_s = frame_idx / fps
                apply_running_pose(model, data, time_s, duration_s)
                update_camera(model, data, camera, time_s)
                renderer.update_scene(data, camera=camera)
                writer.append_data(renderer.render())
                frame_count += 1

                if frame_idx % max(1, fps // 5) == 0:
                    progress, lap_index, _ = lap_progress(time_s, duration_s)
                    trajectory.append(
                        {
                            "time_s": round(time_s, 3),
                            "lap": lap_index + 1,
                            "lap_progress": round(progress, 4),
                            "base_pos": body_position(model, data, "BASE_LINK"),
                        }
                    )
    except Exception as exc:
        raise RuntimeError(f"Failed to write video to {video_path}: {exc}") from exc

    final_pos = body_position(model, data, "BASE_LINK")
    summary = {
        "project": "Aegis Robot Dog Runner",
        "task": "A deterministic 30 second MuJoCo running demo for the Aegis quadruped robot dog.",
        "model": display_path(urdf_path),
        "video": display_path(video_path),
        "trajectory": display_path(trajectory_path),
        "duration_s": duration_s,
        "fps": fps,
        "resolution": [width, height],
        "gait": "three-lap diagonal trot with alternating forward and return passes",
        "success": frame_count == total_frames and duration_s >= 30.0,
        "final_base_pos": final_pos,
        "trajectory_samples": trajectory,
    }

    trajectory_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a 30 second Aegis robot dog running demo.")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJECTORY)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = run_demo(
        urdf_path=args.urdf,
        video_path=args.output,
        trajectory_path=args.trajectory,
        duration_s=args.duration,
        fps=args.fps,
        width=args.width,
        height=args.height,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "trajectory_samples"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
