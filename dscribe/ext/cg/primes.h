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

#include <cstddef>
#include <cstdint>
#include <vector>

#include "cg/limits.h"

namespace cg {

/// The prime table: seeded with 2,3,5,7,11,13,17,19,23,29 and extended by
/// trial division up to the capacity from Limits so every needed factorial
/// argument can be factored.
///
/// Exception policy for this header: bad argument values (out-of-contract
/// Limits) throw std::invalid_argument; index out of range (at()) throws
/// std::out_of_range; capacity exhaustion (cover()) throws
/// CapacityExceeded{PrimeTableExhausted}.
class PrimeTable {
public:
    /// Calls limits.validate(); starts with the ten seed primes
    /// 2,3,5,7,11,13,17,19,23,29.
    explicit PrimeTable(const Limits& limits);
    /// Current number of primes stored.
    [[nodiscard]] std::size_t size() const noexcept;
    /// The index-th prime; throws std::out_of_range if index >= size().
    [[nodiscard]] int at(std::size_t index) const;
    /// The largest stored prime.
    [[nodiscard]] int largest() const noexcept;
    /// True when largest() >= n, i.e. trial division over the table covers
    /// every factor of n.
    [[nodiscard]] bool covers(std::int64_t n) const noexcept;
    /// Extends the table by trial division until EVERY prime <= n is present;
    /// the loop only promises the table covers the factorisation of any
    /// argument <= n, so when n itself is composite the largest stored prime
    /// may stay below n (e.g. cover(30) keeps the ten seed primes with
    /// largest() = 29).  Idempotent; throws
    /// CapacityExceeded{PrimeTableExhausted} when a prime beyond capacity()
    /// would be needed; strong guarantee.
    void cover(std::int64_t n);
    /// limits.maxPrimes: maximum number of primes.
    [[nodiscard]] std::size_t capacity() const noexcept;
    /// Copy of the stored primes.
    [[nodiscard]] std::vector<int> toVector() const;

private:
    /// Maximum number of primes.
    std::size_t capacity_;
    /// Stored primes, ascending.
    std::vector<int> primes_;
};

}  // namespace cg
