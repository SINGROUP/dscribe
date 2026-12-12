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

// Implementation of the integer accumulators with double spill: while prime
// factors are multiplied into the exact integer part, a product that would
// reach the spill threshold moves the accumulated integer into the double
// spill part and restarts the integer at the last prime.

#include "cg/spill.h"

#include <cmath>
#include <ostream>
#include <stdexcept>

namespace cg {
namespace {

/// The spill test "exact * prime >= threshold" evaluated exactly in 64-bit
/// integer arithmetic WITHOUT forming the product: for integers, that is
/// equivalent to exact >= ceil(threshold / prime), so the test cannot
/// overflow however large the operands are — no threshold can force a
/// spurious spill.  (A single-precision rounding of the product could
/// disagree with this exact test only on 8 (exact, prime) pairs, none
/// reachable in practice — see include/cg/spill.h.)
bool reachesThreshold(std::int64_t exact, int prime, std::int64_t threshold) {
    const std::int64_t quotient = threshold / prime;   // prime >= 1: no division by zero
    const std::int64_t remainder = threshold % prime;
    const std::int64_t ceilQuotient = quotient + (remainder != 0 ? 1 : 0);
    return exact >= ceilQuotient;  // >= : equality with the threshold spills.
}

}  // namespace

SpillAccumulator::SpillAccumulator(std::int64_t threshold)
    : threshold_(threshold), exact_(1), spilled_(1.0) {
    if (threshold < 1) {
        throw std::invalid_argument("SpillAccumulator: threshold must be >= 1");
    }
}

SpillAccumulator::SpillAccumulator(std::int64_t threshold, std::int64_t exactValue,
                                   double spilledValue)
    : threshold_(threshold), exact_(exactValue), spilled_(spilledValue) {
    if (threshold < 1) {
        throw std::invalid_argument("SpillAccumulator: threshold must be >= 1");
    }
    if (exactValue < 1) {
        throw std::invalid_argument("SpillAccumulator: exact value must be >= 1");
    }
    if (!std::isfinite(spilledValue) || spilledValue < 1.0) {
        throw std::invalid_argument(
            "SpillAccumulator: spilled value must be finite and >= 1.0");
    }
}

bool SpillAccumulator::multiplyBy(int prime) {
    if (prime < 1) {
        throw std::invalid_argument("SpillAccumulator::multiplyBy: prime must be >= 1");
    }
    if (exact_ < 1) {
        throw std::logic_error("SpillAccumulator::multiplyBy: exact() must be >= 1");
    }
    if (reachesThreshold(exact_, prime, threshold_)) {
        // The accumulated integer moves into the double, and the integer
        // restarts at the last prime.
        spilled_ *= static_cast<double>(exact_);
        exact_ = prime;
        return true;
    }
    exact_ *= prime;  // bounded by the reachesThreshold check
    return false;
}

void SpillAccumulator::multiplySign(Sign sign) {
    if (sign == Sign::Zero) {
        throw std::invalid_argument("SpillAccumulator::multiplySign: sign must be -1 or +1");
    }
    exact_ *= toInt(sign);  // the exact part takes the overall sign
}

std::int64_t SpillAccumulator::threshold() const noexcept {
    return threshold_;
}

std::int64_t SpillAccumulator::exact() const noexcept {
    return exact_;
}

double SpillAccumulator::spilled() const noexcept {
    return spilled_;
}

double SpillAccumulator::value() const noexcept {
    return spilled_ * static_cast<double>(exact_);
}

std::ostream& operator<<(std::ostream& stream, const SpillAccumulator& accumulator) {
    stream << accumulator.exact_;
    if (accumulator.spilled_ != 1.0) {
        stream << '*' << accumulator.spilled_;
    }
    return stream;
}

}  // namespace cg
