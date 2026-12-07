// Read Arrow UTF-8 buffers and count lexical spans without copying each occurrence.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <new>
#include <string>
#include <string_view>
#include <unordered_map>

namespace {
constexpr std::uint8_t letter = 1;
constexpr std::uint8_t word_char = 2;

struct Hash {
    using is_transparent = void;
    std::size_t operator()(std::string_view value) const noexcept {
        return std::hash<std::string_view>{}(value);
    }
};

struct Counts {
    std::unordered_map<std::string, std::uint64_t, Hash, std::equal_to<>> values;
    std::uint64_t valid = 0;
    std::uint64_t overlong = 0;
};

std::uint32_t next_codepoint(const unsigned char*& current, const unsigned char* end) {
    auto first = *current++;
    if (first < 0x80) return first;
    const unsigned count = first < 0xE0 ? 1 : (first < 0xF0 ? 2 : 3);
    if (end - current < count) {
        current = end;
        return 0;
    }
    std::uint32_t value = first & (0x7F >> (count + 1));
    for (unsigned i = 0; i < count; ++i) value = (value << 6) | (*current++ & 0x3F);
    return value < 0x110000 ? value : 0;
}

void add_word(
    Counts& counts, const unsigned char* start, const unsigned char* end,
    unsigned chars, bool has_letter, unsigned max_chars
) {
    if (!has_letter) return;
    if (chars > max_chars) {
        ++counts.overlong;
        return;
    }
    std::string_view word(reinterpret_cast<const char*>(start), end - start);
    auto existing = counts.values.find(word);
    if (existing == counts.values.end()) counts.values.emplace(word, 1);
    else ++existing->second;
    ++counts.valid;
}
}

extern "C" {

void* sozuz_counter_new() noexcept {
    return new(std::nothrow) Counts;
}

void sozuz_counter_free(void* counter) noexcept {
    delete static_cast<Counts*>(counter);
}

int sozuz_counter_add(
    void* counter, const unsigned char* data, const std::int32_t* offsets, const unsigned char* validity,
    const std::uint8_t* classes, std::size_t offset, std::size_t rows, unsigned max_chars
) noexcept {
    auto& counts = *static_cast<Counts*>(counter);
    try {
        for (std::size_t i = offset; i < offset + rows; ++i) {
            if (validity && !(validity[i >> 3] & (1 << (i & 7)))) continue;
            auto current = data + offsets[i];
            const auto end = data + offsets[i+1];
            auto start = current;
            unsigned chars = 0;
            bool has_letter = false;
            while (current < end) {
                const auto before = current;
                const auto cp = next_codepoint(current, end);
                const auto cls = classes[cp];
                if (cls & word_char) {
                    ++chars;
                    has_letter = has_letter || (cls & letter);
                } else if (chars) {
                    add_word(counts, start, before, chars, has_letter, max_chars);
                    chars = 0;
                    has_letter = false;
                    start = current;
                } else {
                    start = current;
                }
            }
            add_word(counts, start, end, chars, has_letter, max_chars);
        }
        return 1;
    } catch (...) {
        return 0;
    }
}

std::uint64_t sozuz_counter_valid(void* counter) noexcept {
    return static_cast<Counts*>(counter)->valid;
}

std::uint64_t sozuz_counter_overlong(void* counter) noexcept {
    return static_cast<Counts*>(counter)->overlong;
}

int sozuz_counter_dump(void* counter, const char* path) noexcept {
    auto file = std::fopen(path, "wb");
    if (!file) return 0;
    for (const auto& [word, count] : static_cast<Counts*>(counter)->values) {
        if (std::fprintf(file, "%s\t%llu\n", word.c_str(), static_cast<unsigned long long>(count)) < 0) {
            std::fclose(file);
            return 0;
        }
    }
    return std::fclose(file) == 0;
}

}
