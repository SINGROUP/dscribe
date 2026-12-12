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
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "cg/primes.h"

namespace cg {

/// An integer or rational held as prime powers over a PrimeTable: the
/// exponent of table().at(i) at index i, under a numerator-positive
/// convention — a factor moved into the running numerator steps the exponent
/// +1, a factor moved out steps it -1.
///
/// Exception policy: bad ARGUMENT values (a negative factorial/integer argument,
/// a foreign table in add(), a null table in the constructor) throw
/// std::invalid_argument; operations whose PRECONDITION fails at run time also
/// throw std::invalid_argument — the factorial and integer methods throw
/// std::invalid_argument exactly when a prime factor of the argument is not in
/// the bound table ("factorability", e.g. 30! is fine on the 10-prime seed
/// table, 31! is not; std::invalid_argument is-a std::logic_error, so callers
/// catching std::logic_error keep working); index out of range throws
/// std::out_of_range.
class PrimeFactorization {
public:
    /// Sentinel returned by highestNonzeroIndex() when empty.
    static constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();

    /// Binds the table whose primes index the exponents.  The table is shared
    /// (all parties observe the same grown table); throws
    /// std::invalid_argument when the pointer is null.
    explicit PrimeFactorization(std::shared_ptr<const PrimeTable> table);

    /// The bound PrimeTable.
    [[nodiscard]] const PrimeTable& table() const noexcept;
    /// Every exponent zero.
    [[nodiscard]] bool isEmpty() const noexcept;
    /// kNone if empty; computed on demand.
    [[nodiscard]] std::size_t highestNonzeroIndex() const noexcept;
    /// Exponent of table().at(index); 0 beyond the stored range.
    /// Throws std::out_of_range when index is beyond the bound table.
    [[nodiscard]] int exponent(std::size_t index) const;
    /// Stored range in exponents (<= table().size()).
    [[nodiscard]] std::size_t size() const noexcept;
    /// Exponents up to and including highestNonzeroIndex(); empty if empty
    /// (the verbosity >= 3 exponent row).
    [[nodiscard]] std::vector<int> trimmedExponents() const;

    /// Sets exponent(index) = value, growing the storage with zeros as needed.
    /// Throws std::out_of_range when index is beyond the bound table.
    void setExponent(std::size_t index, int value);
    /// *= n! (step +1); n <= 1 no-op.  Throws std::invalid_argument for n < 0 and
    /// when a prime factor of some ii = 2..n is NOT IN THE TABLE ("factorability":
    /// 30! is fine on the 10-prime seed table because its largest factor is 29,
    /// 31! is not because it needs the prime 31).  A factor beyond the table
    /// would otherwise be lost silently by trial division; the evaluator never
    /// hits this because it covers the table first.
    void multiplyByFactorial(int n);
    /// /= n! (step -1); n <= 1 no-op; same exceptions as multiplyByFactorial.
    void divideByFactorial(int n);
    /// *= n itself — the prime factorisation of the integer n, NOT its
    /// factorial (each prime enters by its multiplicity in n); n <= 1 no-op;
    /// throws std::invalid_argument for n < 0 and when a prime factor of n is not
    /// in the table (same factorability rule as the factorial methods).
    void multiplyByInteger(int n);
    /// Exponent-wise addition of another factorization into this one (the
    /// accumulated +1/-1 exponent steps of the running sum; the FIRST term of a
    /// sum enters by plain copy — copy construction or operator assignment on
    /// the C++ side, not add()); throws std::invalid_argument unless the tables
    /// are identical.
    void add(const PrimeFactorization& other);
    /// Every exponent *= -1 (sign flip of the accumulated exponents).
    void negate() noexcept;
    /// Every exponent *= factor (e.g. the *= 2 of the final scaling).
    void scaleExponents(int factor) noexcept;
    /// All exponents zero.
    void clear() noexcept;

    /// "2^3*3^-1" over the table primes (exponent 1 terms keep the plain "2^1" form); "1" when empty.
    [[nodiscard]] std::string toString() const;
    /// Exponent-wise equality, comparing by prime index and treating anything beyond either
    /// stored range as zero.
    friend bool operator==(const PrimeFactorization& a, const PrimeFactorization& b) noexcept;

private:
    /// The bound table — never null (the constructor rejects null).
    std::shared_ptr<const PrimeTable> table_;
    /// Exponent of table().at(i) at index i (numerator-positive convention).
    std::vector<int> exponents_;
};

}  // namespace cg
