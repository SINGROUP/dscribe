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

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include "cg/coupling.h"
#include "cg/factorization.h"
#include "cg/primes.h"
#include "cg/status.h"

namespace cg {

/// The Racah sum: the terms k = kMin..kMax (both inclusive), each carrying the
/// sign (-1)^k and the six factorial arguments k! * Pi_t |ia(t) - k|!.
/// Iterating a series and passing term.sign() / term.denominator(table) to
/// RationalSum::addTerm reproduces the evaluator's term loop without the
/// evaluator ever touching the sign rule or the factorial arguments.
///
/// Exception policy for this header: bad argument values (a resolution whose
/// selection is not Allowed, a negative factorial argument, a table that cannot
/// factor an argument) throw std::invalid_argument; a value not representable in
/// the target type throws std::domain_error (propagated from
/// CouplingIndices::factorialArguments).
class RacahSeries {
public:
    /// One term of the sum: k with its sign and its five |ia(t) - k| arguments.
    class Term {
    public:
        /// Built by RacahSeries from a resolved coupling; exposed so tests can
        /// assemble terms by hand.
        Term(int k, Sign sign, std::array<int, 5> factorialArguments) noexcept;

        /// The summation index k (the terms run k = kMin..kMax).
        [[nodiscard]] int k() const noexcept;
        /// The term sign: Positive for even k, Negative for odd k ((-1)^k).
        [[nodiscard]] Sign sign() const noexcept;
        /// |ia(t) - k| for t = 0..4.
        [[nodiscard]] const std::array<int, 5>& factorialArguments() const;
        /// k! * Pi_t |ia(t) - k|! as prime exponents <= 0 over `table` (a pure
        /// DENOMINATOR column: every exponent is non-positive).  k == 0 and
        /// k == 1 contribute no factors (0! = 1! = 1); a factorial argument
        /// <= 1 contributes none.  Throws std::invalid_argument when `table`
        /// cannot factor some argument (cover jp first — every argument is at
        /// most jp for a valid coupling).
        [[nodiscard]] PrimeFactorization denominator(
            const std::shared_ptr<const PrimeTable>& table) const;

        /// Field-wise equality.
        friend bool operator==(const Term& a, const Term& b) noexcept;
        /// !(a == b).
        friend bool operator!=(const Term& a, const Term& b) noexcept;

    private:
        /// The summation index k.
        int k_;
        /// The term sign (-1)^k.
        Sign sign_;
        /// |ia(t) - k|.
        std::array<int, 5> factorialArguments_;
    };

    /// Builds the term list of a resolved coupling.  Throws std::invalid_argument
    /// unless resolution.selection == Selection::Allowed, or when a factorial
    /// argument is negative (defensive: |ia(t) - k| cannot be negative, so a
    /// negative argument means the resolution was never validated); propagates
    /// std::domain_error from CouplingIndices::factorialArguments for absurd
    /// couplings whose argument magnitudes exceed int.
    explicit RacahSeries(const Resolution& resolution);

    /// Number of terms: kMax - kMin + 1; never empty for a valid coupling
    /// (a resolved coupling always has kMax >= kMin).
    [[nodiscard]] std::size_t size() const noexcept;
    /// True when there are no terms (only possible for an unvalidated resolution).
    [[nodiscard]] bool empty() const noexcept;
    /// Iteration over the terms in k order (kMin, kMin+1, ...).
    [[nodiscard]] std::vector<Term>::const_iterator begin() const noexcept;
    /// End of the term range.
    [[nodiscard]] std::vector<Term>::const_iterator end() const noexcept;
    /// The terms in k order.
    [[nodiscard]] const std::vector<Term>& terms() const noexcept;

private:
    /// The terms, ascending k.
    std::vector<Term> terms_;
};

}  // namespace cg
