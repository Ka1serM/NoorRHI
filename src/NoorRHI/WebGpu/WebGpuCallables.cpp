#include <format>

#include "NoorRHI/Core/Backend.h"
#include "NoorRHI/Shaders/WgslModule.h"

namespace NoorRHI::Backend {

std::expected<std::vector<std::byte>, Error> linkFunctions(const std::span<const std::byte> code, const std::span<const LinkedFunction> functions,
                                                           const std::string_view stub, const std::span<const std::string_view> callees) {
    WgslModule module(std::string(reinterpret_cast<const char*>(code.data()), code.size()));
    for (const LinkedFunction& function : functions) {
        const std::string_view donor(reinterpret_cast<const char*>(function.donor.data()), function.donor.size());
        if (std::expected<void, Error> added = module.addFunction(function.name, donor, function.donorName); !added)
            return fail(added.error().code, std::format("linking {}: {}", function.donorName, added.error().message));
    }
    if (std::expected<void, Error> written = module.writeSwitch(stub, callees); !written)
        return std::unexpected(std::move(written.error()));
    const std::string& text = module.getText();
    const auto* bytes = reinterpret_cast<const std::byte*>(text.data());
    return std::vector<std::byte>(bytes, bytes + text.size());
}

}
