from setuptools import setup
package_name = 'combini_brain'
setup(
    name=package_name, version='0.1.0', packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='student', maintainer_email='you@example.com',
    description='Brain node for combini robot', license='MIT',
    entry_points={
        'console_scripts': [
            'brain_node = combini_brain.brain_node:main',
            'bridge_node = combini_brain.bridge_node:main',
            'evaluation_markers = combini_brain.evaluation_markers:main',
            'odom_tf_bridge = combini_brain.odom_tf_bridge:main',
        ],
    },
)
