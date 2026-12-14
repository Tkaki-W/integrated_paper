from glob import glob
from setuptools import setup

setup(
    name="palpation_planner",
    version="0.1.0",
    packages=["palpation_planner", "hand_sim"],   # hand_sim は方策の読み込み（pickle）がこの名前で探すので、名前を変えない
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/palpation_planner"]),
        ("share/palpation_planner", ["package.xml"]),
        ("share/palpation_planner/models", glob("models/*.zip")),
        ("share/palpation_planner/launch", glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Takaki Noda",
    maintainer_email="todo@example.com",
    description="構えの計算（球の式 ＋ 強化学習の補正）",
    license="MIT",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["planner_node = palpation_planner.planner_node:main"]},
)
