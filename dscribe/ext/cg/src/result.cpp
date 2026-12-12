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

#include "cg/result.h"

#include <cmath>
#include <ostream>

namespace cg {

bool operator==(const Trace& a, const Trace& b) noexcept {
    return a.numeratorLength == b.numeratorLength && a.numeratorLimbs == b.numeratorLimbs
        && a.numeratorSign == b.numeratorSign && a.exponents == b.exponents;
}

bool operator!=(const Trace& a, const Trace& b) noexcept { return !(a == b); }

bool Result::hasExactDecomposition() const noexcept {
    return status == Status::Exact && lastSpill == Spill::None;
}

double Result::decomposedValue() const {
    // value = ((scaleNumerator / scaleDenominator) * (numerator / denominator))
    //         / sqrt(radicand * scaleRadicand).  The operation order below is
    // a bit-exactness requirement; do not reorder.
    return ((scaleNumerator / scaleDenominator) *
            (static_cast<double>(numerator) / static_cast<double>(denominator))) /
           std::sqrt(static_cast<double>(radicand) * scaleRadicand);
}

bool operator==(const Result& a, const Result& b) noexcept {
    return a.value == b.value && a.status == b.status && a.numerator == b.numerator
        && a.denominator == b.denominator && a.radicand == b.radicand
        && a.scaleNumerator == b.scaleNumerator && a.scaleDenominator == b.scaleDenominator
        && a.scaleRadicand == b.scaleRadicand && a.lastSpill == b.lastSpill
        && a.stopCode == b.stopCode && a.trace == b.trace;
}

bool operator!=(const Result& a, const Result& b) noexcept { return !(a == b); }

std::ostream& operator<<(std::ostream& stream, const Result& result) {
    stream << "Result{value=" << result.value << ", status=" << result.status
           << ", numerator=" << result.numerator << ", denominator=" << result.denominator
           << ", radicand=" << result.radicand << ", scaleNumerator=" << result.scaleNumerator
           << ", scaleDenominator=" << result.scaleDenominator
           << ", scaleRadicand=" << result.scaleRadicand << ", lastSpill=" << result.lastSpill
           << ", stopCode=" << result.stopCode << ", trace={numeratorLength="
           << result.trace.numeratorLength << ", limbs=" << result.trace.numeratorLimbs.size()
           << ", exponents=" << result.trace.exponents.size()
           << ", numeratorSign=" << result.trace.numeratorSign << "}}";
    return stream;
}

}  // namespace cg
