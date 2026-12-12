/*Copyright 2019 DScribe developers

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

#pragma once

#include <cstddef>
#include <stdexcept>

#include "cg/status.h"

namespace cg {

/// The capacity-error condition as a throwable: carries the StopCode that
/// names the exhausted limit.  The evaluator maps it to Status::CapacityExceeded
/// and the " cg: capacity limit exceeded (stop code ...)" record instead of
/// a value.
class CapacityExceeded : public std::runtime_error {
public:
    /// Builds the message "cg: capacity limit exceeded (stop code 94)".
    explicit CapacityExceeded(StopCode code);
    /// The stop code that triggered the capacity error.
    [[nodiscard]] StopCode code() const noexcept;

private:
    /// The stop code.
    StopCode code_;
};

/// Thrown only by BigInt when an operation needs more limbs than the capacity;
/// callers map it to a StopCode.
class LimbOverflow : public std::runtime_error {
public:
    /// Builds the diagnostic "BigInt result needs N limbs".
    explicit LimbOverflow(std::size_t requiredLimbs);
    /// How many base-10000 limbs the operation needed.
    [[nodiscard]] std::size_t requiredLimbs() const noexcept;

private:
    /// Limbs the overflowing operation needed.
    std::size_t requiredLimbs_;
};

}  // namespace cg
