from glob import glob
import os

from setuptools import setup


package_name = "autohar_lidar_camera_preview"


setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        (
            "share/ament_index/resource_index/packages",
            ["resource/" + package_name],
        ),
        ("share/" + package_name, ["package.xml"]),
        (
            os.path.join("share", package_name, "config"),
            glob("config/*.yaml"),
        ),
        (
            os.path.join("share", package_name, "launch"),
            glob("launch/*.launch.py"),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="zbin",
    maintainer_email="z-Bin0902@users.noreply.github.com",
    description=(
        "Read-only, uncalibrated nominal LiDAR-camera projection preview."
    ),
    license="MIT",
    entry_points={
        "console_scripts": [
            "nominal_overlay_node = "
            "autohar_lidar_camera_preview.preview_node:main",
            "static_projection_viewer = "
            "autohar_lidar_camera_preview.static_viewer:main",
        ],
    },
)
