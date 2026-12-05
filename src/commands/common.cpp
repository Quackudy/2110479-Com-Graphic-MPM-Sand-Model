#include "common.hpp"
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace commands {
// Shared clock helpers for wall time and log timestamps.
double elapsed(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}
std::string timestamp() {
    const std::tm tm = platform::utcTime(std::chrono::system_clock::to_time_t(std::chrono::system_clock::now()));
    std::ostringstream s;
    s << std::put_time(&tm, "%Y-%m-%dT%H:%M:%SZ");
    return s.str();
}
// Append a JSON record to the performance log.
void logRun(const Json &log) {
    std::ofstream file(output / "performance.jsonl", std::ios::app);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file << log.dump() << '\n';
    file.flush();
}

namespace {
std::filesystem::path calculationLockPath() {
    std::filesystem::create_directories(output);
    return output / "calculate.lock";
}
}

CalculationLock::CalculationLock() : lock(calculationLockPath()) {
    if (!lock.acquired())
        throw std::runtime_error("another calculation is already running");
}
} // namespace commands
