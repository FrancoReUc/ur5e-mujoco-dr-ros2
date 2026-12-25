# Third-party assets

Copied from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie),
commit `0b8773ab17a2472e819ac366cd9f73d4df352435`.

| Directory | Model | License |
|---|---|---|
| `universal_robots_ur5e/` | Universal Robots UR5e | BSD-3-Clause, see `LICENSE` |
| `robotiq_2f85/` | Robotiq 2F-85 gripper | BSD (ROS-Industrial), see `LICENSE` |

Upstream files are unmodified. The one addition is
`universal_robots_ur5e/ur5e_2f85.xml`, a copy of `ur5e.xml` that mounts the
gripper at the pose of `attachment_site` using MJCF `<attach>`.
(Its arm-only `home` keyframe is removed.)
