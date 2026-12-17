cmake_minimum_required(VERSION 3.8)
project(combini_simulation)
find_package(ament_cmake REQUIRED)
install(DIRECTORY worlds launch models DESTINATION share/${PROJECT_NAME})
# Layout specs (config/layouts/*.yaml): single source of truth for the worlds,
# ground-truth maps and the guidance destinations (combini_brain.store_layout).
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})
# Procedural store generator (python3 + PyYAML only).
install(PROGRAMS scripts/generate_store.py DESTINATION lib/${PROJECT_NAME})
ament_package()
