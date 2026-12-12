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

#include "cg/errors.h"

#include <string>

namespace cg {
namespace {

/// "BigInt result needs N limbs" (the runtime_error constructor may allocate).
std::string limbOverflowMessage(std::size_t requiredLimbs) {
    return "BigInt result needs " + std::to_string(requiredLimbs) + " limbs";
}

}  // namespace

CapacityExceeded::CapacityExceeded(StopCode code)
    : std::runtime_error("cg: capacity limit exceeded (stop code "
                         + std::to_string(toCode(code)) + ")"),
      code_(code) {}

StopCode CapacityExceeded::code() const noexcept { return code_; }

LimbOverflow::LimbOverflow(std::size_t requiredLimbs)
    : std::runtime_error(limbOverflowMessage(requiredLimbs)), requiredLimbs_(requiredLimbs) {}

std::size_t LimbOverflow::requiredLimbs() const noexcept { return requiredLimbs_; }

}  // namespace cg
