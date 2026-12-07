#include "commands/commands.hpp"
#include "platform.hpp"
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace {
// Translate the storage flags shared by live and offline calculation.
std::optional<GridStorage> gridStorageFlag(std::string_view arg) {
    if (arg == "--sparse-grid-buffers") return GridStorage::Sparse;
    if (arg == "--separate-grid-buffers") return GridStorage::Dual;
    return std::nullopt;
}
} // namespace

// Parse command arguments and hand off to the corresponding file in src/commands.
int main(int argc, char **argv) {
    try {
        const auto exe = platform::executablePath();
        const std::string command = argc >= 2 ? argv[1] : "help";
        if (command == "calculate") {
            std::optional<GridStorage> storage;
            bool hasPath = false;
            auto path = commands::root / "sand.json";
            for (int i = 2; i < argc; ++i) {
                std::string_view arg(argv[i]);
                if (auto mode = gridStorageFlag(arg); mode && !storage) {
                    storage = mode;
                } else if (!arg.starts_with('-') && !hasPath) {
                    path = argv[i];
                    hasPath = true;
                } else throw std::runtime_error("usage: calculate [settings.json] [--separate-grid-buffers | --sparse-grid-buffers]");
            }
            commands::calculate(exe, path, storage.value_or(GridStorage::Shared));
        } else if (command == "benchmark-grids" && argc <= 3) {
            const auto settings = argc == 3 ? std::filesystem::path(argv[2]) : commands::root / "sand.json";
            commands::benchmarkGrids(exe.parent_path(), settings,
                                     commands::output / "grid_benchmark" / settings.stem().concat(".json"));
        } else if (command == "play" || command == "live") {
            uint32_t n = 0;
            bool hasFrames = false;
            std::optional<GridStorage> storage;
            for (int i = 2; i < argc; ++i) {
                std::string_view arg(argv[i]);
                if (auto mode = gridStorageFlag(arg); mode && command == "live" && !storage) {
                    storage = mode;
                } else if (arg == "--frames" && !hasFrames && i + 1 < argc) {
                    std::string value = argv[++i];
                    size_t end = 0;
                    auto parsed = std::stoull(value, &end);
                    if (value.empty() || value[0] == '-' || end != value.size() || parsed > UINT32_MAX)
                        throw std::runtime_error("invalid frame count");
                    n = static_cast<uint32_t>(parsed);
                    hasFrames = true;
                } else throw std::runtime_error("invalid " + command + " option; see --help");
            }
            if (command == "live")
                commands::live(exe, n, storage.value_or(GridStorage::Shared));
            else
                commands::play(n);
        // The Python evaluator invokes these internal commands to read GPU test results.
        } else if ((command == "_fixtures" || command == "_health") && argc == 3)
            commands::fixtures(argv[2], exe.parent_path(), command == "_health");
        else if (command == "evaluate" && argc == 2) {
            return commands::evaluate(exe);
        } else if (command == "help" || command == "--help")
            std::cout
                << "Usage:\n"
                   "  ./run.py calculate [settings.json] [--separate-grid-buffers | --sparse-grid-buffers]   Calculate and replace the saved scene\n"
                   "  ./run.py live [--frames N] [--separate-grid-buffers | --sparse-grid-buffers]   Run and draw live physics\n"
                   "  ./run.py play [--frames N]           Play saved affine particles\n"
                   "  ./run.py benchmark-grids [settings.json]  Compare CK grid memory and time per step\n"
                   "  ./run.py report-grids [json...]      Build an HTML report from benchmark results (run.py only)\n"
                   "  ./run.py evaluate                    Run numerical reference checks\n"
                   "  ./run.py test                        Build and run the ctest suite (run.py only)\n";
        else
            throw std::runtime_error("unknown command; use --help");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
