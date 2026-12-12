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
#include <iosfwd>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cg {

/// Base-10000 big integers: non-negative, least significant limb first, at
/// most limbCapacity() - 1 limbs in use.  Every limb holds a value in
/// [0, 10000).
///
/// Capacity contract: a value may use AT MOST limbCapacity() - 1 limbs; any
/// result that needs exactly limbCapacity() limbs (or more) throws
/// LimbOverflow.  Consequently a capacity-1 BigInt can only hold the value 0,
/// which is why every constructor rejects limbCapacity < 2.
/// Every constructor and method of this header follows one exception policy:
/// bad argument values throw std::invalid_argument (a too-small limb capacity,
/// non-digit input, a factor or divisor < 1, mismatched limb capacities); index
/// out of range throws std::out_of_range (limb()); a value not representable in
/// the target type throws std::domain_error (toInt64, toDouble); a violated
/// run-time precondition of an operation that is a bad argument at the call site
/// (difference() with compare(a, b) < 0) throws std::invalid_argument; invalid
/// object state never occurs (BigInt is always in a valid state); capacity
/// exhaustion throws LimbOverflow.
class BigInt {
public:
    /// Four decimal digits per limb — the fixed-point limb format.
    static constexpr int kBase = 10'000;

    /// The quotient/remainder pair of divmodSmall() (defined after this class;
    /// its members support `const auto [quotient, remainder] = ...`).
    struct DivMod;

    /// Value 0 with the given capacity; throws std::invalid_argument if limbCapacity < 2
    /// (a capacity-1 value could not be non-zero: at most limbCapacity - 1 limbs are usable).
    explicit BigInt(std::size_t limbCapacity);
    /// A BigInt with the given capacity holding the value 1;
    /// throws std::invalid_argument if limbCapacity < 2.
    [[nodiscard]] static BigInt one(std::size_t limbCapacity);
    /// `value` as a big integer; throws std::invalid_argument if limbCapacity < 2 and
    /// LimbOverflow if the value needs more than limbCapacity - 1 limbs.
    [[nodiscard]] static BigInt fromUInt64(std::uint64_t value, std::size_t limbCapacity);
    /// Parses decimal digits only; throws std::invalid_argument for empty, non-digit input
    /// or limbCapacity < 2, and LimbOverflow if the value needs more than limbCapacity - 1 limbs.
    [[nodiscard]] static BigInt fromDecimalString(std::string_view digits, std::size_t limbCapacity);

    /// Maximum limb count.  At most limbCapacity() - 1 limbs are usable
    /// (see the class capacity contract).
    [[nodiscard]] std::size_t limbCapacity() const noexcept;
    /// Limbs in use; 0 for the value zero.
    [[nodiscard]] std::size_t length() const noexcept;
    /// Limb `index`, least significant first; throws std::out_of_range if index >= length().
    [[nodiscard]] int limb(std::size_t index) const;
    /// True when length() == 0.
    [[nodiscard]] bool isZero() const noexcept;
    /// True when the value is exactly 1.
    [[nodiscard]] bool isOne() const noexcept;
    /// True when the value fits in two limbs, i.e. toInt64() can represent it.
    [[nodiscard]] bool fitsInTwoLimbs() const noexcept;
    /// The value as std::int64_t; throws std::domain_error unless fitsInTwoLimbs().
    [[nodiscard]] std::int64_t toInt64() const;
    /// The value as double, following the fixed conversion order: walk limbs
    /// from most significant, adding limb(ilp)*10000 + limb(ilp-1) scaled by
    /// 10000^(ilp-2); throws std::domain_error if zero.  The operation order
    /// is a bit-exactness requirement; do not reorder — and the caller must
    /// compile with -ffp-contract=off so this is not contracted into an fma.
    [[nodiscard]] double toDouble() const;
    /// Plain decimal digits; "0" for zero.
    [[nodiscard]] std::string toDecimalString() const;
    /// True when every limb is in [0, kBase), there is no leading zero limb and
    /// length() <= limbCapacity() - 1; debug aid.
    [[nodiscard]] bool checkInvariants() const noexcept;

    /// this *= factor with factor >= 1; strong exception guarantee; throws LimbOverflow
    /// when a new limb beyond the capacity contract would be needed.
    void multiplyBySmall(int factor);
    /// this *= factor: multiplyBySmall() returning *this for chaining.
    BigInt& operator*=(int factor);
    /// Long division by divisor >= 1.
    [[nodiscard]] DivMod divmodSmall(int divisor) const;

    /// Three-way comparison of the values: -1 / 0 / +1.
    [[nodiscard]] static int compare(const BigInt& a, const BigInt& b) noexcept;
    /// a + b; equal limb capacities required (std::invalid_argument otherwise);
    /// throws LimbOverflow when the result needs more limbs than the capacity contract allows.
    [[nodiscard]] static BigInt sum(const BigInt& a, const BigInt& b);
    /// a - b; requires compare(a, b) >= 0 (a bad argument at the call site:
    /// std::invalid_argument, which is-a std::logic_error) and equal limb
    /// capacities (std::invalid_argument otherwise).
    [[nodiscard]] static BigInt difference(const BigInt& a, const BigInt& b);

    /// Decimal digits (same as toDecimalString()).
    friend std::ostream& operator<<(std::ostream& stream, const BigInt& value);

private:
    /// Maximum limb count.
    std::size_t limbCapacity_;
    /// The value: limbs_[0] is least significant; only length() limbs are meaningful.
    std::vector<int> limbs_;
};

/// The quotient/remainder pair of BigInt::divmodSmall(); the member order
/// supports `const auto [quotient, remainder] = value.divmodSmall(d);`.
struct BigInt::DivMod {
    /// The value divided out (value == quotient * divisor + remainder).
    BigInt quotient;
    /// 0 <= remainder < divisor.
    int remainder;
};

/// Arithmetic and comparison operators: thin wrappers around the statics and
/// the member multiplyBySmall().  operator- has difference()'s precondition
/// compare(a, b) >= 0; operator* shares multiplyBySmall()'s LimbOverflow.
[[nodiscard]] BigInt operator+(const BigInt& a, const BigInt& b);
[[nodiscard]] BigInt operator-(const BigInt& a, const BigInt& b);
[[nodiscard]] BigInt operator*(const BigInt& a, int factor);
[[nodiscard]] bool operator==(const BigInt& a, const BigInt& b) noexcept;
[[nodiscard]] bool operator!=(const BigInt& a, const BigInt& b) noexcept;
[[nodiscard]] bool operator<(const BigInt& a, const BigInt& b) noexcept;
[[nodiscard]] bool operator>(const BigInt& a, const BigInt& b) noexcept;
[[nodiscard]] bool operator<=(const BigInt& a, const BigInt& b) noexcept;
[[nodiscard]] bool operator>=(const BigInt& a, const BigInt& b) noexcept;

}  // namespace cg
