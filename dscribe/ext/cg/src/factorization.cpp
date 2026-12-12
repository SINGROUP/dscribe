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

// Implementation of the prime-exponent register: an integer or rational held
// as prime powers over the shared prime table.  Integers and factorials are
// factorised by trial division against the table primes in ascending order;
// the shared loop bodies are the factorial / integer helpers below.

#include "cg/factorization.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "cg/primes.h"

namespace cg {
namespace {

/// Grows the exponent storage so that index is addressable (new slots read as
/// zero), then applies the delta.
void addExponent(std::vector<int>& exponents, std::size_t index, int delta) {
    if (index >= exponents.size()) {
        exponents.resize(index + 1, 0);
    }
    exponents[index] += delta;
}

/// Adds sign * (the exponents of n!) by factorising every ii = 2..n against the
/// table primes in ascending order.
/// Returns false when some ii has a factor beyond the stored primes.
bool applyFactorial(const PrimeTable& table, std::vector<int>& exponents, int n, int step) {
    for (int ii = 2; ii <= n; ++ii) {
        int remaining = ii;
        for (std::size_t index = 0; index < table.size() && remaining != 1; ++index) {
            const int prime = table.at(index);
            while (remaining % prime == 0) {
                addExponent(exponents, index, step);
                remaining /= prime;
            }
        }
        if (remaining != 1) {
            return false;  // ii has a prime factor the table does not hold
        }
    }
    return true;
}

/// Adds the exponents of the integer n itself by trial division over the table
/// primes in ascending order (each prime is applied as often as it divides n).
/// Returns the unfactorised remainder (1 when n was fully factorised).
int applyInteger(const PrimeTable& table, std::vector<int>& exponents, int n) {
    for (std::size_t index = 0; index < table.size() && n != 1; ++index) {
        const int prime = table.at(index);
        while (n % prime == 0) {
            addExponent(exponents, index, 1);
            n /= prime;
        }
    }
    return n;
}

}  // namespace

PrimeFactorization::PrimeFactorization(std::shared_ptr<const PrimeTable> table)
    : table_(std::move(table)), exponents_() {
    if (table_ == nullptr) {
        throw std::invalid_argument("PrimeFactorization: the prime table pointer is null");
    }
}

const PrimeTable& PrimeFactorization::table() const noexcept { return *table_; }

std::size_t PrimeFactorization::highestNonzeroIndex() const noexcept {
    for (std::size_t index = exponents_.size(); index-- > 0U;) {
        if (exponents_[index] != 0) {
            return index;
        }
    }
    return kNone;
}

bool PrimeFactorization::isEmpty() const noexcept { return highestNonzeroIndex() == kNone; }

int PrimeFactorization::exponent(std::size_t index) const {
    // Beyond the table there is no prime to talk about; inside the table but
    // beyond the stored range the exponent reads as 0 (implicit zero rows).
    if (index >= table_->size()) {
        throw std::out_of_range("PrimeFactorization::exponent: index beyond the prime table");
    }
    return (index < exponents_.size()) ? exponents_[index] : 0;
}

std::size_t PrimeFactorization::size() const noexcept { return exponents_.size(); }

std::vector<int> PrimeFactorization::trimmedExponents() const {
    const std::size_t highest = highestNonzeroIndex();
    if (highest == kNone) {
        return std::vector<int>();
    }
    return std::vector<int>(exponents_.begin(),
        exponents_.begin() + static_cast<std::ptrdiff_t>(highest) + 1);
}

void PrimeFactorization::setExponent(std::size_t index, int value) {
    if (index >= table_->size()) {
        throw std::out_of_range("PrimeFactorization::setExponent: index beyond the prime table");
    }
    if (index >= exponents_.size()) {
        exponents_.resize(index + 1, 0);
    }
    exponents_[index] = value;
}

void PrimeFactorization::multiplyByFactorial(int n) {
    if (n < 0) {
        throw std::invalid_argument("PrimeFactorization: factorial of a negative number");
    }
    if (n <= 1) {
        return;  // 0! = 1! = 1
    }
    // Factorise into a copy first: when some ii = 2..n has a prime factor
    // beyond the stored primes, factors would be lost silently, so the
    // invalid_argument fires instead; the evaluator grows the table to cover
    // jp first, so this never happens there.
    std::vector<int> exponents = exponents_;
    if (!applyFactorial(*table_, exponents, n, 1)) {
        throw std::invalid_argument("PrimeFactorization: factorial argument has factors "
                                    "beyond the largest table prime");
    }
    exponents_.swap(exponents);
}

void PrimeFactorization::divideByFactorial(int n) {
    if (n < 0) {
        throw std::invalid_argument("PrimeFactorization: factorial of a negative number");
    }
    if (n <= 1) {
        return;  // 0! = 1! = 1
    }
    std::vector<int> exponents = exponents_;
    if (!applyFactorial(*table_, exponents, n, -1)) {
        throw std::invalid_argument("PrimeFactorization: factorial argument has factors "
                                    "beyond the largest table prime");
    }
    exponents_.swap(exponents);
}

void PrimeFactorization::multiplyByInteger(int n) {
    if (n < 0) {
        throw std::invalid_argument("PrimeFactorization: negative integer");
    }
    if (n <= 1) {
        return;  // the numbers 0 and 1 have no prime factors
    }
    // Factorise into a copy first: a factor beyond the stored primes would be
    // lost silently, so this function's invalid_argument fires instead and
    // nothing changes.
    std::vector<int> exponents = exponents_;
    const int remainder = applyInteger(*table_, exponents, n);
    if (remainder != 1) {
        throw std::invalid_argument(
            "PrimeFactorization: argument has factors beyond the largest table prime");
    }
    exponents_.swap(exponents);
}

void PrimeFactorization::add(const PrimeFactorization& other) {
    if (&other.table() != table_.get()) {
        throw std::invalid_argument("PrimeFactorization::add: tables differ");
    }
    if (other.exponents_.size() > exponents_.size()) {
        exponents_.resize(other.exponents_.size(), 0);
    }
    for (std::size_t index = 0; index < other.exponents_.size(); ++index) {
        exponents_[index] += other.exponents_[index];
    }
}

void PrimeFactorization::negate() noexcept {
    for (int& exponentValue : exponents_) {
        exponentValue = -exponentValue;
    }
}

void PrimeFactorization::scaleExponents(int factor) noexcept {
    for (int& exponentValue : exponents_) {
        exponentValue *= factor;
    }
}

void PrimeFactorization::clear() noexcept {
    std::fill(exponents_.begin(), exponents_.end(), 0);
}

std::string PrimeFactorization::toString() const {
    const std::size_t highest = highestNonzeroIndex();
    if (highest == kNone) {
        return "1";
    }
    std::string text;
    for (std::size_t index = 0; index <= highest; ++index) {
        if (index != 0U) {
            text += '*';
        }
        text += std::to_string(table_->at(index));
        text += '^';
        text += std::to_string(exponents_[index]);
    }
    return text;
}

bool operator==(const PrimeFactorization& a, const PrimeFactorization& b) noexcept {
    const std::size_t common = std::min(a.exponents_.size(), b.exponents_.size());
    for (std::size_t index = 0; index < common; ++index) {
        if (a.exponents_[index] != b.exponents_[index]) {
            return false;
        }
    }
    for (std::size_t index = common; index < a.exponents_.size(); ++index) {
        if (a.exponents_[index] != 0) {
            return false;
        }
    }
    for (std::size_t index = common; index < b.exponents_.size(); ++index) {
        if (b.exponents_[index] != 0) {
            return false;
        }
    }
    return true;
}

}  // namespace cg
