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

// Implementation of the running Racah sum: each term is a rational
// denominator (a sign and an all-nonpositive prime-exponent register) that is
// combined into the reduced sign-magnitude numerator — the per-prime
// reconcile pass, the base-10000 signed addition and the reduction of the
// numerator back into exponents.

#include "cg/rational_sum.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "cg/errors.h"

namespace cg {

RationalSum::RationalSum(std::shared_ptr<const PrimeTable> table, const Limits& limits)
    : limits_(limits), sign_(Sign::Zero), numerator_(limits.maxLimbs),
      factorization_(std::move(table)) {
    limits.validate();
}

bool RationalSum::isEmpty() const noexcept { return sign_ == Sign::Zero; }

Sign RationalSum::sign() const noexcept { return sign_; }

const BigInt& RationalSum::numerator() const noexcept { return numerator_; }

const PrimeFactorization& RationalSum::factorization() const noexcept { return factorization_; }

const Limits& RationalSum::limits() const noexcept { return limits_; }

void RationalSum::addTerm(Sign termSign, const PrimeFactorization& term) {
    if (termSign == Sign::Zero) {
        throw std::invalid_argument("RationalSum::addTerm: term sign must be -1 or +1");
    }
    if (&term.table() != &factorization_.table()) {
        throw std::invalid_argument("RationalSum::addTerm: term is bound to a different prime table");
    }
    for (std::size_t index = 0; index < term.size(); ++index) {
        if (term.exponent(index) > 0) {
            throw std::invalid_argument(
                "RationalSum::addTerm: term exponents must be <= 0 (the term is a denominator)");
        }
    }

    // First term: the sum adopts the term verbatim with numerator 1 — no
    // negation; the term keeps its nonpositive exponents and the sum keeps
    // the term's sign.
    if (isEmpty()) {
        sign_ = termSign;
        factorization_ = term;
        numerator_ = BigInt::one(limits_.maxLimbs);
        return;
    }

    // The remaining steps run on copies so a CapacityExceeded leaves the sum
    // unchanged (the strong guarantee the header promises).
    PrimeFactorization own = factorization_;
    BigInt numerator = numerator_;
    Sign sign = sign_;
    BigInt termNumerator = BigInt::one(limits_.maxLimbs);  // the term's cross-multiplied numerator

    // One reconcile pass over the union of the nonzero ranges, primes in
    // ascending order — the order is a bit-exactness requirement, and the
    // first capacity failure decides the stop code.  la is the own exponent
    // minus the term's exponent.
    std::size_t last = term.highestNonzeroIndex();
    const std::size_t ownLast = factorization_.highestNonzeroIndex();
    if (ownLast != PrimeFactorization::kNone) {
        last = (last == PrimeFactorization::kNone) ? ownLast : std::max(last, ownLast);
    }
    if (last != PrimeFactorization::kNone) {
        for (std::size_t index = 0; index <= last; ++index) {
            const int prime = factorization_.table().at(index);
            const int acc = own.exponent(index);      // may be positive after a reduction
            const int den = -term.exponent(index);    // >= 0: the term is a denominator
            const int la = acc + den;
            if (la < 0) {
                // The term's cross-multiplied numerator absorbs p^(-la) so
                // both sides share one denominator.
                for (int repeat = 0; repeat < -la; ++repeat) {
                    try {
                        termNumerator.multiplyBySmall(prime);
                    } catch (const LimbOverflow&) {
                        throw CapacityExceeded(StopCode::TermNumeratorOverflow);  // stop code 891
                    }
                }
            } else if (la > 0) {
                // The accumulator numerator absorbs p^la and the own
                // exponent drops to the term's.
                own.setExponent(index, term.exponent(index));
                for (int repeat = 0; repeat < la; ++repeat) {
                    try {
                        numerator.multiplyBySmall(prime);
                    } catch (const LimbOverflow&) {
                        throw CapacityExceeded(StopCode::AccumulatorOverflow);  // stop code 892
                    }
                }
            }
        }
    }

    // Signed addition of the term numerator into the accumulator (both sides
    // are cross-multiplied to a common denominator now): same signs add,
    // opposite signs subtract the smaller magnitude from the larger and keep
    // the larger side's sign; exact cancellation empties the sum.
    try {
        if (sign == termSign) {
            numerator = BigInt::sum(numerator, termNumerator);
        } else {
            const int order = BigInt::compare(numerator, termNumerator);
            if (order > 0) {
                numerator = BigInt::difference(numerator, termNumerator);
            } else if (order < 0) {
                numerator = BigInt::difference(termNumerator, numerator);
                sign = termSign;
            } else {
                // Exact cancellation: the sum resets to zero with cleared
                // exponents.
                sign_ = Sign::Zero;
                numerator_ = BigInt(limits_.maxLimbs);
                factorization_.clear();
                return;
            }
        }
    } catch (const LimbOverflow&) {
        throw CapacityExceeded(StopCode::SumOverflow);  // stop code 893
    }

    // Reduction: strip every table prime out of the numerator back into the
    // exponents, primes in ascending order; skipped while the numerator is 1.
    if (!numerator.isOne()) {
        const PrimeTable& table = factorization_.table();
        for (std::size_t index = 0; index < table.size() && !numerator.isOne(); ++index) {
            const int prime = table.at(index);
            for (;;) {
                const auto [quotient, remainder] = numerator.divmodSmall(prime);
                if (remainder != 0) {
                    break;
                }
                numerator = quotient;
                own.setExponent(index, own.exponent(index) + 1);
                if (numerator.isOne()) {
                    break;  // the numerator is fully stripped
                }
            }
        }
    }

    sign_ = sign;
    numerator_ = numerator;
    factorization_ = own;
}

std::string RationalSum::toString() const {
    if (isEmpty()) {
        return "0";
    }
    std::string text = (sign_ == Sign::Negative) ? "- " : "+ ";
    text += numerator_.toDecimalString();
    text += " * ";
    text += factorization_.toString();
    return text;
}

}  // namespace cg
