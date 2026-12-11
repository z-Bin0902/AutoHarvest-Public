from glob import glob
from setuptools import setup

name = "autohar_segformer"
setup(
    name=name, version="0.1.0", packages=[name],
    package_data={name: ["annotation.html"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + name]),
        ("share/" + name, ["package.xml", "requirements_runtime.txt"]),
        ("share/" + name + "/config", glob("config/*.yaml")),
        ("share/" + name + "/launch", glob("launch/*.launch.py")),
        ("share/" + name + "/scripts", glob("scripts/*.py")),
    ],
    install_requires=["setuptools"], tests_require=["pytest"], zip_safe=True,
    maintainer="zbin", maintainer_email="z-Bin0902@users.noreply.github.com",
    description="SegFormer-B0 deployment with source-aligned semantic images.",
    license="MIT",
    entry_points={"console_scripts": [
        "segformer_node = autohar_segformer.node:main",
        "segment_image = autohar_segformer.cli:main",
        "agriculture_dataset = autohar_segformer.agriculture:main",
    ]},
)
