#pragma once
#include "commands.hpp"
#include "platform.hpp"
#include <chrono>

namespace commands {

using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point begin);
std::string timestamp();
void logRun(const Json &log);

// The offline run holds this lock while checking references and publishing its cache.
class CalculationLock {
  public:
    CalculationLock();

  private:
    platform::FileLock lock;
};

int runReferenceChecks(const std::filesystem::path &executable);
} // namespace commands
