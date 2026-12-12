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

#include "cg/status.h"

namespace cg {

/// One of the exact integer accumulators — the numerator, denominator or
/// radicand of the exact decomposition — together with its double spill
/// factor: while multiplying in prime factors, a product that would reach the
/// spill threshold moves the accumulated integer into the double and restarts
/// the integer at the last prime.
///
/// Exception policy: bad argument values (threshold < 1, exactValue < 1, a
/// non-finite spilledValue, a zero sign) throw std::invalid_argument; an
/// operation called on an object in an invalid STATE (multiplyBy after
/// multiplySign negated the accumulator) throws std::logic_error.
class SpillAccumulator {
public:
    /// Exact part 1, spilled part 1.0 (the denominator's and radicand's
    /// starting state).  Throws std::invalid_argument when threshold < 1.
    explicit SpillAccumulator(std::int64_t threshold);
    /// e.g. exact part 1, spilled part the numerator as double: when the
    /// big-integer numerator needs more than two limbs it moves into the
    /// double wholesale and the exact part restarts at 1; a numerator of at
    /// most two limbs folds into the exact part as limb(1)*10000 + limb(0)
    /// with no spill.  Throws std::invalid_argument when threshold < 1,
    /// exactValue < 1, or spilledValue is not finite / < 1.0.
    SpillAccumulator(std::int64_t threshold, std::int64_t exactValue, double spilledValue);

    /// If exact() >= ceil(threshold / prime) -> spilled() *= exact();
    /// exact() = prime; returns true (the accumulator spilled; the caller sets
    /// the spill flag).  Otherwise exact() *= prime and returns false.  The
    /// spill test keeps the >= semantics (equality with the threshold spills)
    /// and is evaluated EXACTLY in 64-bit integer arithmetic WITHOUT forming
    /// the product: exact() * prime >= threshold is equivalent, for integers,
    /// to exact() >= ceil(threshold / prime) (computed as q = threshold / prime;
    /// r = threshold % prime; q + (r != 0)), so no threshold and no operand
    /// magnitude can force a spurious spill — the test cannot overflow because
    /// it never multiplies.
    ///
    /// A single-precision guard of the form float(exact())*float(prime) >=
    /// threshold would be a cheaper test but is deliberately NOT used: it can
    /// differ from the exact test only for 8 (exact, prime) pairs —
    /// (49994998,2) (49994999,2) (33329999,3) (19997999,5) (3447931,29)
    /// (1492388,67) (1369726,73) (729854,137) — whose true products are
    /// 99,989,995 .. 99,989,999, each rounded UP to 99,990,000 by binary32.
    /// For the denominator and radicand accumulators the disagreement is
    /// unreachable by construction: they start at 1 and only ever hold
    /// products of table primes <= 311 (the table is covered only to
    /// jp <= 312, so no prime beyond 311 ever enters, and the factors fold in
    /// one prime at a time), and none of the 8 values is 311-smooth — every
    /// one has a prime factor > 311 (49994998 = 2*67*509*733,
    /// 49994999 = 73*137*4999, 33329999 is prime, 19997999 = 7*2856857,
    /// 3447931 is prime, 1492388 = 2^2*509*733, 1369726 = 2*137*4999,
    /// 729854 = 2*73*4999).  For the numerator that proof does not apply: it
    /// starts at the reduced Racah numerator, which is built by signed
    /// addition across the term loop and is not smooth (e.g. 24179, itself a
    /// prime, for the coupling (13,16,23,-7,10)), so one of the 8 values could
    /// in principle arise as that numerator times table primes.  Evidence for
    /// the numerator instead: an exhaustive instrumented search of every valid
    /// input with doubled j-sum <= 174 — 172.9M inputs, 3.3e9 guard
    /// evaluations, each computed with both guard variants — found 0
    /// disagreements.  Consequence if a disagreement ever occurred: only the
    /// status code (OverflowToDouble instead of Exact), lastSpill, numerator
    /// and scaleNumerator could differ, and value by at most 1-2 ulp — never
    /// a wrong sign and never a wrong zero.
    /// Throws std::invalid_argument when prime < 1 (a bad argument) and
    /// std::logic_error when exact() < 1 (the accumulator was already negated by
    /// multiplySign — calling an operation in that invalid STATE is a logic error).
    bool multiplyBy(int prime);
    /// Multiplies the exact part by the sum's sign.  Throws std::invalid_argument
    /// for sign == Sign::Zero (the sum's sign is only ever -1 or +1 here: an
    /// exactly cancelled sum has no exact part to scale).
    void multiplySign(Sign sign);
    /// The spill threshold (the default is 99'990'000).
    [[nodiscard]] std::int64_t threshold() const noexcept;
    /// The integer part: the numerator, denominator or radicand.
    [[nodiscard]] std::int64_t exact() const noexcept;
    /// The spilled double part: the corresponding scale factor.
    [[nodiscard]] double spilled() const noexcept;
    /// spilled() * double(exact()) — the c-times-w product that
    /// Result::decomposedValue() combines as ((c1/c2)*(w1/w2))/sqrt(w3*c3).
    [[nodiscard]] double value() const noexcept;
    /// "<exact>[*<spilled>]" — the spilled part is omitted when it is 1.0.
    friend std::ostream& operator<<(std::ostream& stream, const SpillAccumulator& accumulator);

private:
    /// Spill threshold.
    std::int64_t threshold_;
    /// Integer accumulator (the exact part).
    std::int64_t exact_;
    /// Spilled factor (the double part).
    double spilled_;
};

}  // namespace cg
