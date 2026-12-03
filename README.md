# Fast TD3-Based Dynamic Stair Locomotion and Whole-Body Stability Control for the Unitree G1 Humanoid Robot

> by Salar Mokhtari Laleh

[![Demo video](https://img.youtube.com/vi/ex4oP5zhIZI/maxresdefault.jpg)](https://youtu.be/ex4oP5zhIZI)

**Video:** https://youtu.be/ex4oP5zhIZI

A simulated Unitree G1 humanoid learns, with reinforcement learning only, to climb 10 stairs, stabilise on the
landing, make a learned 180° U-turn, line up with a parallel 10-step flight, walk down and finish standing
without falling.

- Algorithm: **FastTD3** only (no PPO, SAC or standard TD3). Simulator: **MuJoCo** only.
- 15 controlled joints (legs and waist) at 50 Hz, arms held by PD. Asymmetric actor-critic (actor 201 inputs, critic 323).
- A route planner supplies only forward speed and yaw rate. The turn itself is learned by the policy.
- A 23-level curriculum (stand, walk, turn, single steps, 10 stairs up, down, round trip, full task). A level
  is passed only at 80% or more success on noise-free probe episodes, never on reward alone.

## Results

Final policy of one run (about 20.9 M environment steps, 4.7 h on CPU), evaluated **without exploration noise**,
20 episodes per row. Success = 10 steps up, U-turn, 10 steps down, standing 2 s, no fall.

| Condition | Full task success |
|---|---|
| Nominal physics | 100% |
| Randomised physics, sensor noise, pushes | 95% |
| Second G1 model variant | 100% |

An independent check computed from raw simulator state gave 20 of 20 successful U-turns.

### Limitations
- Simulation only. Nothing was tested on a real robot. Do not deploy this policy.
- One training seed and 20 evaluation episodes per condition.
- Assumed actuator torque curve; no real terrain perception or localisation (course geometry is known).
- GPU / MJX training is not implemented or tested; harder disturbances are untested.

## Install
```bash
conda create -n g1_stairs python=3.10 -y
conda activate g1_stairs
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```
`environment.yml` lists the exact environment used. If ROS 2 is sourced in your shell, prefix commands with
`env -u PYTHONPATH`.

## Usage
```bash
python main.py train --profile cpu --run-name run1 --minutes 120
python main.py train --profile cpu --run-name run1 --minutes 120 --resume checkpoints/run1/latest.pt
python main.py evaluate checkpoints/run1/latest.pt --episodes 20
python main.py plot logs/run1
python main.py visualize --checkpoint checkpoints/run1/latest.pt --level uturn10_final --overview --skeleton
python evaluation/verify_uturn.py checkpoints/run1/latest.pt        # independent U-turn check
python visualization/make_side_by_side_video.py --checkpoint checkpoints/run1/latest.pt --paper --out demo.mp4
```
Stop training safely with Ctrl-C: it saves `latest.pt` and the replay buffer.
Trained checkpoints are not included in this repository; train your own with the commands above.

## Layout
| Path | Content |
|---|---|
| `assets/unitree_g1/` | Unitree G1 URDFs, meshes and generated MJCF (BSD-3, see its `LICENSE`) |
| `configurations/` | Robot, environment / reward / randomisation, and training profiles (YAML) |
| `environments/` | Stair geometry, route planner, MuJoCo model, batched environment, rewards |
| `algorithms/fast_td3/` | Upstream FastTD3 reference, replay buffer, agent, trainer |
| `training/` | `train.py`, `curriculum.py` |
| `evaluation/`, `visualization/` | Noise-free evaluation and metrics; viewer, plots, videos |
| `tests/` | Unit tests (`tests/test_fasttd3.py` also needs the upstream FastTD3 repository cloned under `references/`) |

## Acknowledgements
FastTD3 (upstream authors) and the Unitree G1 model files (Unitree Robotics, BSD-3). This project is an
independent reproduction for study and is not affiliated with either.
