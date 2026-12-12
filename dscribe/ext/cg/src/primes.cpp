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

#include "cg/primes.h"

#include <utility>

#include "cg/errors.h"

namespace cg {

PrimeTable::PrimeTable(const Limits& limits)
    : capacity_(0), primes_{2, 3, 5, 7, 11, 13, 17, 19, 23, 29} {
    limits.validate();
    capacity_ = limits.maxPrimes;
}

std::size_t PrimeTable::size() const noexcept { return primes_.size(); }

int PrimeTable::at(std::size_t index) const { return primes_.at(index); }

int PrimeTable::largest() const noexcept { return primes_.back(); }

bool PrimeTable::covers(std::int64_t n) const noexcept {
    return static_cast<std::int64_t>(largest()) >= n;
}

void PrimeTable::cover(std::int64_t n) {
    if (covers(n)) {
        return;
    }
    // Build into a temporary so a CapacityExceeded leaves *this unchanged (strong guarantee).
    std::vector<int> extended = primes_;
    // Trial division with the known primes while p*p <= candidate;
    // a candidate is prime when no stored prime up to its square root divides it.
    const auto isPrime = [&extended](std::int64_t candidate) {
        for (const int knownPrime : extended) {
            const std::int64_t prime = static_cast<std::int64_t>(knownPrime);
            if (prime * prime > candidate) {
                return true;
            }
            if (candidate % prime == 0) {
                return false;
            }
        }
        return true;
    };
    std::int64_t candidate = static_cast<std::int64_t>(largest()) + 1;
    while (candidate <= n) {
        if (isPrime(candidate)) {
            if (extended.size() == capacity_) {
                // No room for the next prime: stop code 94.
                throw CapacityExceeded(StopCode::PrimeTableExhausted);
            }
            extended.push_back(static_cast<int>(candidate));
        }
        if (candidate == n) {
            break;
        }
        ++candidate;
    }
    primes_.swap(extended);
}

std::size_t PrimeTable::capacity() const noexcept { return capacity_; }

std::vector<int> PrimeTable::toVector() const { return primes_; }

}  // namespace cg
