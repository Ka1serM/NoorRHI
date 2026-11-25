#include <format>

#include "NoorRHI/Core/Backend.h"
#include "NoorRHI/Shaders/SpirvModule.h"

namespace NoorRHI::Backend {

std::expected<std::vector<std::byte>, Error> linkFunctions(const std::span<const std::byte> code, const std::span<const LinkedFunction> functions,
                                                           const std::string_view stub, const std::span<const std::string_view> callees) {
    SpirvModule module;
    if (std::expected<void, Error> read = module.read({reinterpret_cast<const std::uint32_t*>(code.data()), code.size() / 4}); !read)
        return std::unexpected(std::move(read.error()));
    for (const LinkedFunction& function : functions) {
        const std::span<const std::uint32_t> donor{reinterpret_cast<const std::uint32_t*>(function.donor.data()), function.donor.size() / 4};
        if (std::expected<void, Error> added = module.addFunction(function.name, donor, function.donorName); !added)
            return fail(added.error().code, std::format("linking {}: {}", function.donorName, added.error().message));
    }
    if (std::expected<void, Error> written = module.writeSwitch(stub, callees); !written)
        return std::unexpected(std::move(written.error()));
    const std::vector<std::uint32_t> words = module.write();
    const auto* bytes = reinterpret_cast<const std::byte*>(words.data());
    return std::vector<std::byte>(bytes, bytes + words.size() * sizeof(std::uint32_t));
}

}
