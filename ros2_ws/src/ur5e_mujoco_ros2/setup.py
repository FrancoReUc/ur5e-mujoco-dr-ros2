from setuptools import setup

PACKAGE = "ur5e_mujoco_ros2"

setup(
    name=PACKAGE,
    version="0.1.0",
    packages=[PACKAGE],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE}"]),
        (f"share/{PACKAGE}", ["package.xml"]),
        (f"share/{PACKAGE}/config", ["config/fastdds_shm.xml"]),
        (f"share/{PACKAGE}/launch", ["launch/closed_loop.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ur5e_mujoco maintainers",
    maintainer_email="maintainer@example.com",
    description="Closed-loop RGB-D pick-and-place: MuJoCo sim node and ONNX policy node.",
    license="MIT",
    entry_points={
        "console_scripts": [
            f"mujoco_sim_node = {PACKAGE}.mujoco_sim_node:main",
            f"rgbd_policy_node = {PACKAGE}.rgbd_policy_node:main",
        ],
    },
)
