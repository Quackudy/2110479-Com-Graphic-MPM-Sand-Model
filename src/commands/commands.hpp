#pragma once
#include "simulation_config.hpp"

namespace commands {

inline const std::filesystem::path root = PROJECT_DIRECTORY;
inline const auto output = root / "output";
inline const auto cachePath = output / "scene.bin";

void calculate(const std::filesystem::path &executable, const std::filesystem::path &configPath,
               GridStorage storage);
void live(const std::filesystem::path &executable, uint32_t stopAfter, GridStorage storage);
void play(uint32_t stopAfter);
void benchmarkGrids(const std::filesystem::path &shaders, const std::filesystem::path &settings,
                    const std::filesystem::path &reportPath);
int evaluate(const std::filesystem::path &executable);
void fixtures(const std::filesystem::path &directory, const std::filesystem::path &shaders,
              bool healthOnly);
} // namespace commands
