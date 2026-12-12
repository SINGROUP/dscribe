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

#include <iosfwd>

namespace cg {

/// The status code of a computation: the value of the CLI ind column and of
/// Result::ind().
enum class Status : int {
    /// |m| > j or triangle inequality: the coefficient is zero (the status code stays 0).
    Vanishes = 0,
    /// c = j1 / (j2 * sqrt(j3)); also returned when the Racah sum cancels to zero.
    Exact = 1,
    /// value is correct but an integer accumulator spilled into a double scale factor
    /// (the spill flag is set).
    OverflowToDouble = 2,
    /// inconsistent quantum numbers: j1+j2+j3 or some j_k+m_k is odd.
    Invalid = -1,
    /// prime table or big-integer capacity exhausted; see StopCode.
    CapacityExceeded = -2
};

/// The stop code: which capacity limit a computation ran into.  The values
/// 891/892/893/94 are this library's stop-code contract — the number printed
/// in the capacity-error record — and are part of the output; they stay as
/// they are.
enum class StopCode : int {
    /// No capacity error.
    None = 0,
    /// a term's scaled numerator reached the big-integer limb limit
    TermNumeratorOverflow = 891,
    /// the running numerator reached the big-integer limb limit while scaling a term
    AccumulatorOverflow = 892,
    /// the summed numerator carried into a limb beyond the limit
    SumOverflow = 893,
    /// the prime table's capacity was exhausted (jp >= 313 needs a 65th prime)
    PrimeTableExhausted = 94
};

/// The sign of an exact quantity — the running Racah sum, or an individual
/// Racah term ((-1)^k: Negative for odd k).  The empty sum and an exactly
/// cancelled quantity carry Zero.
enum class Sign : int {
    Negative = -1,
    Zero = 0,
    Positive = 1
};

/// The spill flag: which integer accumulator last spilled into its double scale
/// factor.  The value is the LAST assignment: spills overwrite each other, and
/// a non-None value is observable through Status::OverflowToDouble.
enum class Spill : int {
    /// No accumulator spilled.
    None = 0,
    /// The exact numerator overflowed into the scaleNumerator factor.
    Numerator = 1,
    /// The exact denominator overflowed into the scaleDenominator factor.
    Denominator = 2,
    /// The exact radicand overflowed into the scaleRadicand factor.
    Radicand = 3
};

/// The status code carried by `status`: the value of the CLI ind column.
[[nodiscard]] constexpr int toInd(Status status) noexcept { return static_cast<int>(status); }

/// The stop code carried by `code`, as printed in the capacity-error record.
[[nodiscard]] constexpr int toCode(StopCode code) noexcept { return static_cast<int>(code); }

/// The plain integer a Sign carries: -1, 0 or +1 (the multiplier applied to the
/// exact numerator when the sum's sign is folded in).
[[nodiscard]] constexpr int toInt(Sign sign) noexcept { return static_cast<int>(sign); }

/// The plain integer a Spill carries: the value of the spill flag.
[[nodiscard]] constexpr int toInt(Spill spill) noexcept { return static_cast<int>(spill); }

/// Prints the enumerator name plus its integer, e.g. "Exact(1)".
std::ostream& operator<<(std::ostream& stream, Status status);

/// Prints the enumerator name plus its integer, e.g. "PrimeTableExhausted(94)" and "None(0)".
std::ostream& operator<<(std::ostream& stream, StopCode code);

/// Prints the enumerator name plus its integer, e.g. "Positive(1)" and "Zero(0)".
std::ostream& operator<<(std::ostream& stream, Sign sign);

/// Prints the enumerator name plus its integer, e.g. "None(0)" and "Radicand(3)".
std::ostream& operator<<(std::ostream& stream, Spill spill);

}  // namespace cg
