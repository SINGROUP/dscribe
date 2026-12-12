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

// Implementation of the final scaling and conversion: the register of the
// reduced Racah sum is squared (every exponent doubled — the square root
// takes half), then scaled by the number jc + 1, by 1/jp! and by the nine
// ib(a,k)! factors; evaluate() then moves the exact big-integer numerator and
// the factorisation into the exact + spilled accumulators and computes the
// double value.

#include "cg/radical.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#include "cg/spill.h"

namespace cg {
namespace {

/// True when the 64-bit value fits int (the guard applied to every narrowing
/// of a std::int64_t member into an int argument below).
bool narrowableToInt(std::int64_t value) noexcept {
    return value >= static_cast<std::int64_t>(std::numeric_limits<int>::min())
        && value <= static_cast<std::int64_t>(std::numeric_limits<int>::max());
}

}  // namespace

Radical::Radical(const RationalSum& sum, const CouplingIndices& indices)
    : sign_(sum.sign()), numerator_(sum.numerator()), factorization_(sum.factorization()) {
    if (sign_ == Sign::Zero) {
        return;  // a zero sum skips the whole scaling block
    }

    // Double every exponent: the square root takes half.
    factorization_.scaleExponents(2);
    // Multiply by the NUMBER jc + 1 = indices.jc + 1 (not its factorial).
    // The addition runs in 64 bits and narrows behind an explicit range check:
    // jc = INT_MAX (reachable only through direct use — evaluate() exits
    // through the prime table's stop code 94 before this line) throws
    // std::domain_error instead of wrapping the int argument.
    const std::int64_t scaled = static_cast<std::int64_t>(indices.jc) + 1;
    if (!narrowableToInt(scaled)) {
        throw std::domain_error("Radical: jc + 1 does not fit int");
    }
    factorization_.multiplyByInteger(static_cast<int>(scaled));
    // Divide by jp! (jp = (ja+jb+jc+2)/2); the table covers jp or the
    // divideByFactorial std::invalid_argument documents the lost factors.
    // jp is a std::int64_t member, so the narrowing gets the same explicit
    // range check as jc + 1.
    if (!narrowableToInt(indices.jp)) {
        throw std::domain_error("Radical: jp does not fit int");
    }
    factorization_.divideByFactorial(static_cast<int>(indices.jp));
    // Multiply by ib(a,k)! for all nine table entries.
    for (std::size_t a = 0; a < indices.ib.size(); ++a) {
        for (std::size_t k = 0; k < indices.ib[a].size(); ++k) {
            factorization_.multiplyByFactorial(indices.ib[a][k]);
        }
    }
}

Sign Radical::sign() const noexcept { return sign_; }

const BigInt& Radical::numerator() const noexcept { return numerator_; }

const PrimeFactorization& Radical::factorization() const noexcept { return factorization_; }

Result Radical::evaluate(const Limits& limits) const {
    Result result;

    // A zero sum converts to the exact zero decomposition: value 0, unit
    // factors, Status::Exact, no spill, no stop code.
    if (sign_ == Sign::Zero) {
        result.value = 0.0;
        result.status = Status::Exact;
        result.numerator = 0;
        result.denominator = 1;
        result.radicand = 1;
        result.scaleNumerator = 1.0;
        result.scaleDenominator = 1.0;
        result.scaleRadicand = 1.0;
        result.lastSpill = Spill::None;
        result.stopCode = StopCode::None;
        return result;
    }

    // The denominator and radicand accumulators start exact at 1; the
    // numerator moves in whole when it fits two limbs, and a larger
    // numerator is converted to its double up front into the spilled part.
    const std::int64_t threshold = limits.spillThreshold;
    SpillAccumulator num(threshold);
    SpillAccumulator den(threshold);
    SpillAccumulator rad(threshold);
    Spill lastSpill = Spill::None;
    if (numerator_.length() > 2U) {
        lastSpill = Spill::Numerator;  // the numerator spilled before any folding
        num = SpillAccumulator(threshold, 1, numerator_.toDouble());
    } else {
        num = SpillAccumulator(threshold, numerator_.toInt64(), 1.0);
    }

    // Fold the factorisation into the numerator (exponents >= 0), the
    // denominator (exponents < 0) and the odd part under the radical.
    // Every exponent is doubled already, so |e| / 2 powers of p are
    // distributed; `lastSpill` keeps the last spill that occurred.
    const std::size_t highest = factorization_.highestNonzeroIndex();
    if (highest != PrimeFactorization::kNone) {
        for (std::size_t index = 0; index <= highest; ++index) {
            const int prime = factorization_.table().at(index);
            const int original = factorization_.exponent(index);
            int exponent = original;
            if (exponent % 2 != 0) {  // the odd part of a negative e is odd too
                exponent += 1;
                if (rad.multiplyBy(prime)) {
                    lastSpill = Spill::Radicand;
                }
            }
            const int powers = (exponent < 0 ? -exponent : exponent) / 2;
            for (int repeat = 0; repeat < powers; ++repeat) {
                if (original >= 0) {
                    if (num.multiplyBy(prime)) {
                        lastSpill = Spill::Numerator;
                    }
                } else {
                    if (den.multiplyBy(prime)) {
                        lastSpill = Spill::Denominator;
                    }
                }
            }
        }
    }

    // The numerator takes the overall sign, applied after the loop.
    num.multiplySign(sign_);

    // The value combines the exact and spilled parts exactly as
    // Result::decomposedValue() computes it; that operation order is a
    // bit-exactness requirement.
    result.numerator = num.exact();
    result.denominator = den.exact();
    result.radicand = rad.exact();
    result.scaleNumerator = num.spilled();
    result.scaleDenominator = den.spilled();
    result.scaleRadicand = rad.spilled();
    result.value = result.decomposedValue();
    result.status = (lastSpill != Spill::None) ? Status::OverflowToDouble : Status::Exact;
    result.lastSpill = lastSpill;
    result.stopCode = StopCode::None;

    // The verbosity-3 trace: the exact numerator limbs (unsigned; only the
    // top printed limb carries the sign), the numerator sign, and the
    // exponent vector up to its true highest nonzero index.
    result.trace.numeratorLength = static_cast<int>(numerator_.length());
    result.trace.numeratorLimbs.reserve(numerator_.length());
    for (std::size_t index = 0; index < numerator_.length(); ++index) {
        result.trace.numeratorLimbs.push_back(numerator_.limb(index));
    }
    result.trace.numeratorSign = sign_;
    result.trace.exponents = factorization_.trimmedExponents();
    return result;
}

std::string Radical::toString() const {
    std::string text = (sign_ == Sign::Negative) ? "- " : "+ ";
    text += numerator_.toDecimalString();
    text += " * sqrt(";
    text += factorization_.toString();
    text += ')';
    return text;
}

}  // namespace cg
