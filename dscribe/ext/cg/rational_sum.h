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

#include <memory>
#include <string>

#include "cg/bigint.h"
#include "cg/factorization.h"
#include "cg/limits.h"
#include "cg/primes.h"
#include "cg/status.h"

namespace cg {

/// The running Racah sum S = sign() * numerator() *
/// Pi p_i^factorization().exponent(i): each term of the k = kMin..kMax loop
/// is combined into the reduced numerator, whose prime factors are stripped
/// back into the factorization.
///
/// Exception policy for this header: bad argument values (an out-of-contract
/// Limits, a zero term sign, a foreign table, a positive term exponent, a null
/// table) throw std::invalid_argument; capacity exhaustion throws
/// CapacityExceeded{TermNumeratorOverflow, AccumulatorOverflow or SumOverflow}.
class RationalSum {
public:
    /// Validates limits (std::invalid_argument) and starts empty (zero sign,
    /// zero numerator).  The table is shared (all parties observe the same
    /// grown table); throws std::invalid_argument when the pointer is null.
    RationalSum(std::shared_ptr<const PrimeTable> table, const Limits& limits);

    /// No term has been accumulated yet; isEmpty() holds exactly when
    /// sign() == Sign::Zero.
    [[nodiscard]] bool isEmpty() const noexcept;
    /// The sum's sign: Negative, Zero or Positive.
    [[nodiscard]] Sign sign() const noexcept;
    /// The reduced numerator: the big integer left after its table-coverable
    /// prime factors are stripped into the factorization.
    [[nodiscard]] const BigInt& numerator() const noexcept;
    /// The accumulated exponents, numerator-positive.
    [[nodiscard]] const PrimeFactorization& factorization() const noexcept;
    /// The injected capacity knobs (maxLimbs bounds the big-integer
    /// accumulators, maxPrimes bounds the table).
    [[nodiscard]] const Limits& limits() const noexcept;

    /// Adds the term termSign / Pi p_i^{term.exponent(i)}: the term is a pure
    /// DENOMINATOR — every term exponent is <= 0, as built by
    /// PrimeFactorization::divideByFactorial.  The FIRST term of an empty sum
    /// is copied UN-NEGATED; later terms are reconciled prime by prime: the
    /// term's denominator and the sum's numerator are scaled to a common
    /// exponent difference, the signed numerators are added, and the result is
    /// reduced with its factors stripped back into the factorization.
    ///
    /// Throws std::invalid_argument for a foreign table, a non +/-1 sign or a
    /// positive term exponent, and CapacityExceeded{TermNumeratorOverflow,
    /// AccumulatorOverflow or SumOverflow} (the stop codes 891/892/893) when a
    /// big-integer accumulator outgrows the limb capacity.  The sum is
    /// unchanged when it throws.
    void addTerm(Sign termSign, const PrimeFactorization& term);

    /// Diagnostic rendering of sign, numerator and the factorization string.
    [[nodiscard]] std::string toString() const;

private:
    /// Capacity knobs, stored by value (the caller's reference may be a temporary).
    Limits limits_;
    /// The sum's sign.
    Sign sign_ = Sign::Zero;
    /// The reduced numerator.
    BigInt numerator_;
    /// The accumulated exponents (numerator-positive).
    PrimeFactorization factorization_;
};

}  // namespace cg
