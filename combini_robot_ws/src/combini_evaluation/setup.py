from glob import glob
from setuptools import setup

package_name = 'combini_evaluation'
setup(
    name=package_name, version='0.1.0', packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='student', maintainer_email='you@example.com',
    description='Benchmark scenarios, simulated customers and ground-truth metrics',
    license='MIT', tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'pedestrian_sim = combini_evaluation.pedestrian_sim:main',
            'scenario_runner = combini_evaluation.scenario_runner:main',
            'run_benchmark = combini_evaluation.benchmark:main',
            'analyze_results = combini_evaluation.analyze:main',
        ],
    },
)
