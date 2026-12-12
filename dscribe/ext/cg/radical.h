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

#include <string>

#include "cg/bigint.h"
#include "cg/coupling.h"
#include "cg/factorization.h"
#include "cg/rational_sum.h"
#include "cg/result.h"
#include "cg/status.h"

namespace cg {

/// sign * numerator * sqrt(Pi p_i^e_i): the coefficient in exact form.  Holds
/// the reduced Racah sum after the final scaling.
///
/// Exception policy for this header: a table that cannot factor a scaling
/// argument throws std::invalid_argument (an argument-context precondition —
/// std::invalid_argument is-a std::logic_error, so callers catching
/// std::logic_error keep working).
class Radical {
public:
    /// Copies the sum and applies the final scaling: exponents *= 2; *= the
    /// NUMBER (j3 + 1) itself — indices.jc + 1, the doubled j3 plus one, NOT
    /// its factorial; /= jp!; *= Pi ib(a,k)!.  No-op scaling when the sum
    /// is empty (the sign is Zero).
    /// Throws std::invalid_argument from the factorisation helpers when a
    /// factorial argument needs a prime beyond the sum's table — the caller is
    /// expected to have covered the table to jp first.  The 64-bit members are
    /// narrowed behind explicit range checks: jc + 1 and jp that do not fit
    /// int throw std::domain_error (a latent-overflow guard on the public API;
    /// unreachable through evaluate(), which exits through cover(jp) ->
    /// StopCode::PrimeTableExhausted first, but reachable by direct use of
    /// this class).
    Radical(const RationalSum& sum, const CouplingIndices& indices);

    /// The sum's sign, carried through the scaling.
    [[nodiscard]] Sign sign() const noexcept;
    /// The reduced numerator, carried through the scaling.
    [[nodiscard]] const BigInt& numerator() const noexcept;
    /// The exponents sitting under the square root after the final scaling.
    [[nodiscard]] const PrimeFactorization& factorization() const noexcept;
    /// Converts the big-integer numerator into the exact integer parts
    /// (moving it into the double factor when it needs more than two limbs),
    /// folds the factorization into the numerator/denominator/radicand
    /// accumulators with spill checks, applies the sign and computes the
    /// value; returns the Result (status OverflowToDouble when any accumulator
    /// spilled, tracked in lastSpill).
    [[nodiscard]] Result evaluate(const Limits& limits) const;
    /// Diagnostic rendering of sign, numerator and the exponents under the radical.
    [[nodiscard]] std::string toString() const;

private:
    /// The sum's sign.
    Sign sign_ = Sign::Zero;
    /// The reduced numerator.
    BigInt numerator_;
    /// The exponents under the radical, after the final scaling.
    PrimeFactorization factorization_;
};

}  // namespace cg
