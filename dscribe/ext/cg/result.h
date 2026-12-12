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

#include <cstdint>
#include <iosfwd>
#include <vector>

#include "cg/status.h"

namespace cg {

/// What the verbosity >= 3 records show: the exact big-integer numerator
/// written digit-group by digit-group and the accumulated prime exponents
/// written in six-column fields, ten per record.
struct Trace {
    /// Number of numerator limbs in use.
    int numeratorLength = 0;
    /// The numerator's limbs, least significant limb first, unsigned magnitude.
    std::vector<int> numeratorLimbs;
    /// Sign of the accumulated numerator: Positive or Negative when the sum is
    /// non-empty, Zero otherwise (printing signs only the top limb).
    Sign numeratorSign = Sign::Zero;
    /// The prime exponents up to the highest nonzero index — trimmed by
    /// design, so trailing zero exponents are absent.
    std::vector<int> exponents;

    /// Field-wise equality: the exponent vectors are trimmed by design, so two
    /// traces are equal exactly when every printed field matches.
    friend bool operator==(const Trace& a, const Trace& b) noexcept;
    /// !(a == b).
    friend bool operator!=(const Trace& a, const Trace& b) noexcept;
};

/// The outcome of one ClebschGordanEvaluator::evaluate() call: the coefficient
/// value, the status code, the exact integer decomposition, the spill flag and
/// the stop code.
struct Result {
    /// The coefficient value in double, as computed by decomposedValue().
    double value = 0.0;
    /// The status of the computation: the value of the CLI ind column (see ind()).
    Status status = Status::Vanishes;
    /// The exact integer numerator; whatever overflowed into double lives in scaleNumerator.
    std::int64_t numerator = 0;
    /// The exact integer denominator (1 when nothing accumulated); overflow lives in scaleDenominator.
    std::int64_t denominator = 1;
    /// The integer accumulated under the square root (1 when nothing
    /// accumulated); overflow lives in scaleRadicand.
    std::int64_t radicand = 1;
    /// The spilled numerator factor (1.0 when the numerator never spilled).
    double scaleNumerator = 1.0;
    /// The spilled denominator factor (1.0 when the denominator never spilled).
    double scaleDenominator = 1.0;
    /// The spilled factor under the square root (1.0 when the radicand never spilled).
    double scaleRadicand = 1.0;
    /// The spill flag: set when an integer accumulator spilled into its scale
    /// factor — the LAST spill wins (Numerator -> scaleNumerator, Denominator ->
    /// scaleDenominator, Radicand -> scaleRadicand).
    Spill lastSpill = Spill::None;
    /// The stop code: which capacity limit ended the computation (None unless
    /// status is CapacityExceeded).
    StopCode stopCode = StopCode::None;
    /// The exact big-integer view shown by the verbosity >= 3 records.
    Trace trace;

    /// The status code carried by status: the value of the CLI ind column.
    [[nodiscard]] int ind() const noexcept { return toInd(status); }
    /// True when status == Exact && lastSpill == Spill::None: the value is
    /// exactly the numerator/denominator/sqrt(radicand) decomposition.
    [[nodiscard]] bool hasExactDecomposition() const noexcept;
    /// ((c1/c2)*(w1/w2))/sqrt(w3*c3) evaluated in double — c1/c2/c3 stand for
    /// scaleNumerator/scaleDenominator/scaleRadicand and w1/w2/w3 for the signed
    /// numerator/denominator/radicand.  The association order is a
    /// bit-exactness requirement; do not reorder: re-associating the expression
    /// changes the last bit for some spilled inputs.
    [[nodiscard]] double decomposedValue() const;

    /// Field-wise equality; value compares with ==, so +0.0 == -0.0.
    friend bool operator==(const Result& a, const Result& b) noexcept;
    /// !(a == b).
    friend bool operator!=(const Result& a, const Result& b) noexcept;
};

/// One line: value, status, the exact parts, the scale factors, lastSpill, stopCode.
std::ostream& operator<<(std::ostream& stream, const Result& result);

}  // namespace cg
