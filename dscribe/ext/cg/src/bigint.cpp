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

#include "cg/bigint.h"

#include <algorithm>
#include <cmath>
#include <ostream>
#include <stdexcept>
#include <utility>

#include "cg/errors.h"

namespace cg {

BigInt::BigInt(std::size_t limbCapacity) : limbCapacity_(limbCapacity), limbs_() {
    // At most limbCapacity - 1 limbs are usable, so a capacity-1 value could only
    // ever be zero; every non-zero value needs capacity >= 2.
    if (limbCapacity_ < 2) {
        throw std::invalid_argument("BigInt limb capacity must be at least 2");
    }
}

BigInt BigInt::one(std::size_t limbCapacity) {
    // The value 1 is a single limb.  The constructor enforces capacity >= 2.
    BigInt value(limbCapacity);
    value.limbs_.push_back(1);
    return value;
}

BigInt BigInt::fromUInt64(std::uint64_t value, std::size_t limbCapacity) {
    // Repeated divmod by 10000: the limbs are the base-10000 digits, least
    // significant first.  The constructor enforces capacity >= 2; the check below keeps at most
    // limbCapacity - 1 limbs (the class capacity contract).
    BigInt result(limbCapacity);
    while (value != 0) {
        result.limbs_.push_back(static_cast<int>(value % static_cast<std::uint64_t>(kBase)));
        value /= static_cast<std::uint64_t>(kBase);
    }
    if (result.limbs_.size() >= limbCapacity) {
        throw LimbOverflow(result.limbs_.size());
    }
    return result;
}

BigInt BigInt::fromDecimalString(std::string_view digits, std::size_t limbCapacity) {
    if (digits.empty()) {
        throw std::invalid_argument("BigInt::fromDecimalString: empty input");
    }
    BigInt result(limbCapacity);  // constructor enforces capacity >= 2
    // value = value * 10 + digit; a carry past the top limb grows the temporary,
    // so an over-long input ends with limbs_.size() >= limbCapacity and throws.
    for (const char character : digits) {
        if (character < '0' || character > '9') {
            throw std::invalid_argument("BigInt::fromDecimalString: non-digit input");
        }
        int carry = static_cast<int>(character - '0');
        for (std::size_t i = 0; i < result.limbs_.size(); ++i) {
            const std::int64_t combined =
                static_cast<std::int64_t>(result.limbs_[i]) * 10 + carry;
            result.limbs_[i] = static_cast<int>(combined % kBase);
            carry = static_cast<int>(combined / kBase);
        }
        while (carry > 0) {
            result.limbs_.push_back(carry % kBase);
            carry /= kBase;
        }
    }
    if (result.limbs_.size() >= limbCapacity) {
        throw LimbOverflow(result.limbs_.size());
    }
    return result;
}

std::size_t BigInt::limbCapacity() const noexcept { return limbCapacity_; }

std::size_t BigInt::length() const noexcept { return limbs_.size(); }

int BigInt::limb(std::size_t index) const { return limbs_.at(index); }

bool BigInt::isZero() const noexcept { return limbs_.empty(); }

bool BigInt::isOne() const noexcept { return limbs_.size() == 1 && limbs_[0] == 1; }

bool BigInt::fitsInTwoLimbs() const noexcept { return limbs_.size() <= 2; }

std::int64_t BigInt::toInt64() const {
    if (!fitsInTwoLimbs()) {
        throw std::domain_error("BigInt value does not fit in two base-10000 limbs");
    }
    const std::int64_t high = (limbs_.size() >= 2) ? static_cast<std::int64_t>(limbs_[1]) : 0;
    const std::int64_t low = (limbs_.size() >= 1) ? static_cast<std::int64_t>(limbs_[0]) : 0;
    return high * kBase + low;
}

double BigInt::toDouble() const {
    if (isZero()) {
        throw std::domain_error("BigInt value is zero; cannot convert to double");
    }
    // Walk limb pairs from the most significant end, exactly as written: the
    // operation order is a bit-exactness requirement; do not reorder.
    const std::size_t n = limbs_.size();
    double c1 = 0.0;
    for (std::size_t jlp = 0; jlp < n; jlp += 2) {
        const std::size_t ilp = n - jlp;  // 1-based index of the pair's top limb
        if (ilp != 1) {
            const double wa = (ilp > 2) ? std::pow(10000.0, static_cast<double>(ilp - 2)) : 1.0;
            const double wb =
                static_cast<double>(limbs_[ilp - 1]) * 10000.0 + static_cast<double>(limbs_[ilp - 2]);
            c1 = c1 + wb * wa;
        } else {
            c1 = c1 + static_cast<double>(limbs_[0]);
        }
    }
    return c1;
}

std::string BigInt::toDecimalString() const {
    if (limbs_.empty()) {
        return "0";
    }
    std::string digits = std::to_string(limbs_.back());
    for (std::size_t i = limbs_.size() - 1; i-- > 0;) {
        int remaining = limbs_[i];
        for (int place = kBase / 10; place >= 1; place /= 10) {
            digits.push_back(static_cast<char>('0' + (remaining / place) % 10));
        }
    }
    return digits;
}

bool BigInt::checkInvariants() const noexcept {
    if (limbs_.size() >= limbCapacity_) {
        return false;
    }
    for (const int limbValue : limbs_) {
        if (limbValue < 0 || limbValue >= kBase) {
            return false;
        }
    }
    if (!limbs_.empty() && limbs_.back() == 0) {
        return false;
    }
    return true;
}

void BigInt::multiplyBySmall(int factor) {
    if (factor < 1) {
        throw std::invalid_argument("BigInt::multiplyBySmall requires factor >= 1");
    }
    if (factor == 1) {
        return;
    }
    // Multiply every limb, then propagate carries, all in
    // std::int64_t so any positive int factor is safe; swap in only on success.
    std::vector<int> multiplied(limbs_.size(), 0);
    std::int64_t carry = 0;
    for (std::size_t i = 0; i < limbs_.size(); ++i) {
        const std::int64_t product =
            static_cast<std::int64_t>(limbs_[i]) * static_cast<std::int64_t>(factor) + carry;
        multiplied[i] = static_cast<int>(product % kBase);
        carry = product / kBase;
    }
    while (carry > 0) {
        multiplied.push_back(static_cast<int>(carry % kBase));
        carry /= kBase;
    }
    // A result of limbCapacity() or more limbs breaks the capacity contract
    // (the callers map it to stop codes 891 / 892); the object stays unchanged.
    if (multiplied.size() >= limbCapacity_) {
        throw LimbOverflow(multiplied.size());
    }
    limbs_.swap(multiplied);
}

BigInt::DivMod BigInt::divmodSmall(int divisor) const {
    if (divisor < 1) {
        throw std::invalid_argument("BigInt::divmodSmall requires divisor >= 1");
    }
    // Long division from the top limb: at each step the running value is
    // remainder*10000 + limb; the quotient limb is value / divisor and the
    // new remainder is value % divisor.
    BigInt quotient(limbCapacity_);
    std::vector<int> quotientLimbs(limbs_.size(), 0);
    int remainder = 0;
    for (std::size_t i = limbs_.size(); i-- > 0;) {
        const std::int64_t current =
            static_cast<std::int64_t>(remainder) * kBase + static_cast<std::int64_t>(limbs_[i]);
        quotientLimbs[i] = static_cast<int>(current / divisor);
        remainder = static_cast<int>(current % divisor);
    }
    while (!quotientLimbs.empty() && quotientLimbs.back() == 0) {
        quotientLimbs.pop_back();
    }
    quotient.limbs_ = std::move(quotientLimbs);
    return DivMod{std::move(quotient), remainder};
}

int BigInt::compare(const BigInt& a, const BigInt& b) noexcept {
    if (a.limbs_.size() != b.limbs_.size()) {
        return (a.limbs_.size() < b.limbs_.size()) ? -1 : 1;
    }
    for (std::size_t i = a.limbs_.size(); i-- > 0;) {
        if (a.limbs_[i] != b.limbs_[i]) {
            return (a.limbs_[i] < b.limbs_[i]) ? -1 : 1;
        }
    }
    return 0;
}

BigInt BigInt::sum(const BigInt& a, const BigInt& b) {
    if (a.limbCapacity_ != b.limbCapacity_) {
        throw std::invalid_argument("BigInt::sum requires equal limb capacities");
    }
    BigInt result(a.limbCapacity_);
    const std::size_t longest = std::max(a.limbs_.size(), b.limbs_.size());
    int carry = 0;
    for (std::size_t i = 0; i < longest; ++i) {
        const int left = (i < a.limbs_.size()) ? a.limbs_[i] : 0;
        const int right = (i < b.limbs_.size()) ? b.limbs_[i] : 0;
        const int digit = left + right + carry;
        result.limbs_.push_back(digit % kBase);
        carry = digit / kBase;
    }
    if (carry != 0) {
        result.limbs_.push_back(carry);
    }
    // The sum is built least significant limb first; a carry that would reach
    // limbCapacity() limbs breaks the capacity contract (the callers map it to
    // stop code 893).
    if (result.limbs_.size() >= result.limbCapacity_) {
        throw LimbOverflow(result.limbs_.size());
    }
    return result;
}

BigInt BigInt::difference(const BigInt& a, const BigInt& b) {
    if (a.limbCapacity_ != b.limbCapacity_) {
        throw std::invalid_argument("BigInt::difference requires equal limb capacities");
    }
    if (compare(a, b) < 0) {
        // std::invalid_argument is-a std::logic_error, so both documented contracts hold.
        throw std::invalid_argument("BigInt::difference requires compare(a, b) >= 0");
    }
    BigInt result(a.limbCapacity_);
    int borrow = 0;
    for (std::size_t i = 0; i < a.limbs_.size(); ++i) {
        const int right = (i < b.limbs_.size()) ? b.limbs_[i] : 0;
        int digit = a.limbs_[i] - right - borrow;
        if (digit < 0) {
            digit += kBase;
            borrow = 1;
        } else {
            borrow = 0;
        }
        result.limbs_.push_back(digit);
    }
    while (!result.limbs_.empty() && result.limbs_.back() == 0) {
        result.limbs_.pop_back();
    }
    return result;
}

/// a + b (sum).  a - b is difference() and shares its compare(a, b) >= 0
/// precondition; a * factor shares multiplyBySmall()'s LimbOverflow.  The
/// comparisons are compare(); == is value equality regardless of capacity.
BigInt operator+(const BigInt& a, const BigInt& b) { return BigInt::sum(a, b); }

BigInt operator-(const BigInt& a, const BigInt& b) { return BigInt::difference(a, b); }

BigInt& BigInt::operator*=(int factor) {
    multiplyBySmall(factor);
    return *this;
}

BigInt operator*(const BigInt& a, int factor) {
    BigInt result(a);
    result *= factor;
    return result;
}

bool operator==(const BigInt& a, const BigInt& b) noexcept { return BigInt::compare(a, b) == 0; }

bool operator!=(const BigInt& a, const BigInt& b) noexcept { return !(a == b); }

bool operator<(const BigInt& a, const BigInt& b) noexcept { return BigInt::compare(a, b) < 0; }

bool operator>(const BigInt& a, const BigInt& b) noexcept { return BigInt::compare(a, b) > 0; }

bool operator<=(const BigInt& a, const BigInt& b) noexcept { return BigInt::compare(a, b) <= 0; }

bool operator>=(const BigInt& a, const BigInt& b) noexcept { return BigInt::compare(a, b) >= 0; }

std::ostream& operator<<(std::ostream& stream, const BigInt& value) {
    // Stream the digits as const char*: the free std::string operator<< would emit a
    // reference to an ABI-tagged libc++ symbol the shipped dylib does not export.
    const std::string digits = value.toDecimalString();
    stream << digits.c_str();
    return stream;
}

}  // namespace cg
