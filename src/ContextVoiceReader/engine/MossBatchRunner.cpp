#include "moss_tts.h"
#include "audio_io.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {
std::string argument(int argc, char** argv, const std::string& name) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) return argv[i + 1];
    }
    return {};
}

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t start = 0;
    for (;;) {
        const auto pos = line.find('\t', start);
        if (pos == std::string::npos) {
            fields.push_back(line.substr(start));
            break;
        }
        fields.push_back(line.substr(start, pos - start));
        start = pos + 1;
    }
    return fields;
}
}

int main(int argc, char** argv) {
    const auto model = argument(argc, argv, "--model");
    const auto codec = argument(argc, argv, "--codec");
    const auto tokenizer = argument(argc, argv, "--tokenizer");
    const auto input = argument(argc, argv, "--input");

    if (model.empty() || codec.empty() || tokenizer.empty() || input.empty()) {
        std::cerr << "Usage: contextvoicereader-moss-batch --model FILE --codec FILE --tokenizer FILE --input FILE\n";
        return 2;
    }

    std::ifstream manifest(std::filesystem::u8path(input), std::ios::binary);
    if (!manifest) {
        std::cerr << "Could not open batch manifest: " << input << "\n";
        return 2;
    }

    moss::Local tts;
    std::cout << "[engine] Loading MOSS-TTS-Local-Transformer v1.5 weights once...\n" << std::flush;
    if (!tts.load(model, codec, tokenizer)) {
        std::cerr << "[engine] Failed to load the local v1.5 model or codec.\n";
        return 3;
    }
    std::cout << "[engine] Model loaded. Starting batch.\n" << std::flush;

    std::string line;
    int total = 0;
    int failed = 0;
    while (std::getline(manifest, line)) {
        if (line.empty()) continue;
        const auto fields = split_tabs(line);
        if (fields.size() != 5) {
            std::cerr << "[item] ERROR\tmanifest row must contain exactly five tab-separated fields\n";
            ++failed;
            continue;
        }

        const auto& prompt_id = fields[0];
        const auto& language_code = fields[1];
        const auto& reference_path = fields[2];
        const auto& text = fields[3];
        const auto& output_path = fields[4];
        if (prompt_id.empty() || (language_code != "en" && language_code != "hu") ||
            reference_path.empty() || text.empty() || output_path.empty()) {
            std::cerr << "[item] ERROR\tinvalid manifest fields for " << prompt_id << "\n";
            ++failed;
            continue;
        }

        ++total;
        std::cout << "[item] START\t" << prompt_id << "\n" << std::flush;

        moss::LocalParams params;
        params.reference_wav = reference_path;
        params.language = language_code == "hu" ? "Hungarian" : "English";
        params.instruction = "None";
        params.greedy = true;
        params.seed = 0;

        std::vector<float> audio;
        int sample_rate = 0;
        if (!tts.tts(text, params, &audio, &sample_rate)) {
            std::cerr << "[item] FAIL\t" << prompt_id << "\tTTS generation returned false\n" << std::flush;
            ++failed;
            continue;
        }

        const auto output = std::filesystem::u8path(output_path);
        std::error_code ec;
        std::filesystem::create_directories(output.parent_path(), ec);
        if (ec || !moss::save_wav(output_path, audio, sample_rate, tts.channels())) {
            std::cerr << "[item] FAIL\t" << prompt_id << "\tCould not save generated WAV\n" << std::flush;
            ++failed;
            continue;
        }

        std::cout << "[item] DONE\t" << prompt_id << "\t" << sample_rate
                  << " Hz\t" << tts.channels() << " ch\t"
                  << audio.size() << " samples\n" << std::flush;
    }

    std::cout << "[engine] Finished. Items: " << total << ", failed: " << failed << "\n" << std::flush;
    return failed == 0 ? 0 : 4;
}
