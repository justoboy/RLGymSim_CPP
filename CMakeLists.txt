cmake_minimum_required (VERSION 3.8)

project("RLGymSim_CPP")

# Add all headers and code files (library sources only; ScenarioRunner.cpp has main())
file(GLOB_RECURSE FILES_SRC "src/RLGymSim_CPP/*.cpp" "src/RLGymSim_CPP/*.h")
add_library(RLGymSim_CPP STATIC ${FILES_SRC})
target_include_directories(RLGymSim_CPP PUBLIC "src/")

# Set C++ version to 20
set_target_properties(RLGymSim_CPP PROPERTIES LINKER_LANGUAGE CXX)
set_target_properties(RLGymSim_CPP PROPERTIES CXX_STANDARD 20)

# Include RocketSim
add_subdirectory("${PROJECT_SOURCE_DIR}/RocketSim")
target_link_libraries(RLGymSim_CPP RocketSim)

# Scenario runner executable (fixed-seed equivalence gate)
add_executable(ScenarioRunner "src/ScenarioRunner.cpp")
set_target_properties(ScenarioRunner PROPERTIES CXX_STANDARD 20)
target_link_libraries(ScenarioRunner RLGymSim_CPP)

# Scratch benchmark harness (pre-authorized scratch space)
add_executable(scratch "src/scratch.cpp")
set_target_properties(scratch PROPERTIES CXX_STANDARD 20)
target_link_libraries(scratch RLGymSim_CPP)

# Fixture gate (pure obs-builder equivalence invariants + golden dumps)
add_executable(FixtureGate "src/FixtureGate.cpp")
set_target_properties(FixtureGate PROPERTIES CXX_STANDARD 20)
target_link_libraries(FixtureGate RLGymSim_CPP)

# Parity gate (cross-language obs equivalence: parse fixture -> C++ builder -> dump obs)
add_executable(ParityGate "src/ParityGate.cpp")
set_target_properties(ParityGate PROPERTIES CXX_STANDARD 20)
target_link_libraries(ParityGate RLGymSim_CPP)

# Env-throughput benchmark (C++ half of the Python-vs-C++ env speed test; reads the dumped action stream)
add_executable(EnvThroughput "src/EnvThroughput.cpp")
set_target_properties(EnvThroughput PROPERTIES CXX_STANDARD 20)
target_link_libraries(EnvThroughput RLGymSim_CPP)

# DashDetector unit harness (synthetic tick sequences -> latched DashBits assertions)
add_executable(DashProbe "src/DashProbe.cpp")
set_target_properties(DashProbe PROPERTIES CXX_STANDARD 20)
target_link_libraries(DashProbe RLGymSim_CPP)

# DashFeasibility: real-engine tick-window measurements for dash execution at 15 Hz
add_executable(DashFeasibility "src/DashFeasibility.cpp")
set_target_properties(DashFeasibility PROPERTIES CXX_STANDARD 20)
target_link_libraries(DashFeasibility RLGymSim_CPP)