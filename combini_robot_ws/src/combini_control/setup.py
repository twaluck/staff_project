from setuptools import setup

package_name = 'combini_control'

setup(
    name=package_name, version='0.2.0', packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='student', maintainer_email='you@example.com',
    description='Arm/neck gestures, simulated range sensors and teleop for the combini robot',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'keyboard_teleop = combini_control.keyboard_teleop:main',
            'gesture_node = combini_control.gesture_node:main',
            'range_sensors_node = combini_control.range_sensors_node:main',
            'chime_node = combini_control.chime_node:main',
        ],
    },
)
