#pragma once

#include <expected>
#include <memory>

#include "NoorRHI/Core/Error.h"

namespace NoorRHI {

class Device;
namespace Backend {
struct Access;
struct TimestampQuery;
}

class TimestampQuery {
public:
    [[nodiscard]] std::expected<void, Error> open(Device& device);

    double getMilliseconds() const;
    explicit operator bool() const { return backend != nullptr; }

private:
    friend struct Backend::Access;
    std::shared_ptr<Backend::TimestampQuery> backend;
};

}
