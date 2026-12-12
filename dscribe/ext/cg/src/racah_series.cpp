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

// Implementation of the Racah term enumeration: one Term per summation index
// k in [kMin, kMax], each with its sign (-1)^k and the five factorial
// arguments |ia(t) - k|.

#include "cg/racah_series.h"

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace cg {

// -------------------------------------------------------------------- Term

RacahSeries::Term::Term(int k, Sign sign, std::array<int, 5> factorialArguments) noexcept
    : k_(k), sign_(sign), factorialArguments_(factorialArguments) {}

int RacahSeries::Term::k() const noexcept { return k_; }

Sign RacahSeries::Term::sign() const noexcept { return sign_; }

const std::array<int, 5>& RacahSeries::Term::factorialArguments() const {
    return factorialArguments_;
}

PrimeFactorization RacahSeries::Term::denominator(
    const std::shared_ptr<const PrimeTable>& table) const {
    // The term denominator: 1 / (k! * the five |ia(t)-k|!), i.e. a
    // prime-exponent register with every exponent <= 0.  n <= 1 is a no-op in
    // divideByFactorial, so k == 0/1 and arguments <= 1 contribute nothing.
    PrimeFactorization denominator(table);
    denominator.divideByFactorial(k_);
    for (const int argument : factorialArguments_) {
        denominator.divideByFactorial(argument);
    }
    return denominator;
}

bool operator==(const RacahSeries::Term& a, const RacahSeries::Term& b) noexcept {
    return a.k_ == b.k_ && a.sign_ == b.sign_ && a.factorialArguments_ == b.factorialArguments_;
}

bool operator!=(const RacahSeries::Term& a, const RacahSeries::Term& b) noexcept {
    return !(a == b);
}

// ------------------------------------------------------------- RacahSeries

RacahSeries::RacahSeries(const Resolution& resolution) {
    if (resolution.selection != Selection::Allowed) {
        throw std::invalid_argument(
            "RacahSeries: the coupling must resolve to Selection::Allowed");
    }
    const CouplingIndices& indices = resolution.indices;
    // k runs in 64 bits: an input whose kMin == kMax == INT_MAX (reachable only
    // through direct RacahSeries use -- evaluate() exits through the prime
    // table's stop code 94 first) would overflow a 32-bit ++k after the final
    // term, which is undefined behaviour.  In 64 bits the wrap is well-defined
    // and the loop merely ends; inside the body k <= kMax <= INT_MAX always
    // fits int, so the narrowing below is in range by construction.
    for (std::int64_t k = indices.kMin; k <= indices.kMax; ++k) {
        const int current = static_cast<int>(k);
        const std::array<int, 5> arguments = indices.factorialArguments(current);
        for (const int argument : arguments) {
            if (argument < 0) {
                throw std::invalid_argument(
                    "RacahSeries: a factorial argument is negative");
            }
        }
        // The term sign is (-1)^k.
        const Sign sign = (current % 2 == 0) ? Sign::Positive : Sign::Negative;
        terms_.emplace_back(current, sign, arguments);
    }
}

std::size_t RacahSeries::size() const noexcept { return terms_.size(); }

bool RacahSeries::empty() const noexcept { return terms_.empty(); }

std::vector<RacahSeries::Term>::const_iterator RacahSeries::begin() const noexcept {
    return terms_.begin();
}

std::vector<RacahSeries::Term>::const_iterator RacahSeries::end() const noexcept {
    return terms_.end();
}

const std::vector<RacahSeries::Term>& RacahSeries::terms() const noexcept { return terms_; }

}  // namespace cg
