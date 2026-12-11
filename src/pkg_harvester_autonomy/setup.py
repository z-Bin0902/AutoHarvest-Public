from glob import glob
import os

from setuptools import find_packages, setup

package_name = "pkg_harvester_autonomy"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ("share/ament_index/resource_index/packages",
            ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="router",
    maintainer_email="ReginaWileyfng@consultant.com",
    description="Stage 6 coverage path generation + Nav2 driving.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        'console_scripts': [
            'coverage_bt = pkg_harvester_autonomy.coverage_bt:main',
            'coverage_mission = pkg_harvester_autonomy.coverage_mission:main',
            'coverage_navigator = pkg_harvester_autonomy.coverage_navigator:main',
            'local_planner = pkg_harvester_autonomy.local_planner:main',
            'simulation_command_gate = pkg_harvester_autonomy.control_validation.ros_nodes:gate_main',
            'guarded_coverage = pkg_harvester_autonomy.control_validation.ros_nodes:mission_main',
        ],
    },
)
