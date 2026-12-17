from setuptools import setup
package_name = 'combini_audio'
setup(
    name=package_name, version='0.1.0', packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='student', maintainer_email='you@example.com',
    description='Speech-to-text and text-to-speech nodes', license='MIT',
    entry_points={
        'console_scripts': [
            'tts_node = combini_audio.tts_node:main',
            'stt_node = combini_audio.stt_node:main',
        ],
    },
)
