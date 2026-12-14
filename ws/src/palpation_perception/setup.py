from glob import glob
from setuptools import setup

setup(
    name="palpation_perception",
    version="0.1.0",
    packages=["palpation_perception"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/palpation_perception"]),
        ("share/palpation_perception", ["package.xml"]),
        ("share/palpation_perception/models", glob("models/*.pt")),
        ("share/palpation_perception/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Takaki Noda",
    maintainer_email="todo@example.com",
    description="D405 で腫瘍を見つけて形を測る",
    license="MIT",
    entry_points={"console_scripts": ["perception_node = palpation_perception.perception_node:main",
                                    "rs_tcp_node = palpation_perception.rs_tcp_node:main"]},
)
