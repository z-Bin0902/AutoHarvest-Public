from setuptools import setup

package_name = "rviz_satellite_demo"

setup(
    name=package_name,
    version="4.3.1",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Tim Clephas",
    maintainer_email="tim.clephas@nobleo.nl",
    description="NavSatFix publisher used by the rviz_satellite demo.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "publish_demo_data = rviz_satellite_demo.publish_demo_data:main",
        ],
    },
)
