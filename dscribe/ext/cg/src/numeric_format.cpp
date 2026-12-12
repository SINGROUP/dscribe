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

// The fixed-width numeric output formats of cg::NumericFormat: the record
// layouts of the report.  Integer fields right-justify and overflow to
// asterisks; the double field prints a sign, "0.", the correctly rounded
// digits, 'E' and a signed exponent; and every trace record is " " followed
// by up to ten fields (five columns per limb field, six per exponent field).

#include "cg/numeric_format.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace cg {
namespace {

/// Field helpers that need no format state: the zero-padded lower-limb fields
/// and the shared ten-fields-per-record layout.
struct RecordFields {
    /// One 5-column field for a lower limb: right-justified with the leading
    /// blanks after the sign column replaced by zeros, e.g. limb 2 -> " 0002".
    [[nodiscard]] static std::string limbField(int limb) {
        std::string field = NumericFormat::integer(limb, 5);
        for (std::size_t index = 1; index < field.size(); ++index) {
            if (field[index] != ' ') {
                break;
            }
            field[index] = '0';
        }
        return field;
    }

    /// Splits formatted fields into records of at most ten, each prefixed with
    /// a single literal blank; continuation records repeat the same layout.
    [[nodiscard]] static std::vector<std::string> chunkedRecords(
        const std::vector<std::string>& fields) {
        std::vector<std::string> lines;
        for (std::size_t start = 0; start < fields.size(); start += 10U) {
            std::string line = " ";
            const std::size_t end = std::min(start + 10U, fields.size());
            for (std::size_t index = start; index < end; ++index) {
                line += fields[index];
            }
            lines.push_back(std::move(line));
        }
        return lines;
    }
};

}  // namespace

// ------------------------------------------------------------------ field editors

std::string NumericFormat::integer(long long value, int width) {
    const std::size_t columns = width > 0 ? static_cast<std::size_t>(width) : 0U;
    std::string text = std::to_string(value);
    if (text.size() > columns) {
        return std::string(columns, '*');
    }
    text.insert(0U, columns - text.size(), ' ');
    return text;
}

std::string NumericFormat::real(double value, int width, int decimals) {
    const std::size_t columns = width > 0 ? static_cast<std::size_t>(width) : 0U;
    const std::size_t digitsWanted = decimals > 0 ? static_cast<std::size_t>(decimals) : 1U;
    if (!std::isfinite(value)) {
        return std::string(columns, '*');  // NaN and both infinities overflow the field
    }
    const bool negative = std::signbit(value);
    const double magnitude = std::fabs(value);
    std::string digits(digitsWanted, '0');
    int exponent = 0;  // zero keeps the "0.0000000E+00" shape
    if (magnitude > 0.0) {
        // High-precision expansion ("d.<40 digits>e<+-XX>"), correctly rounded by
        // snprintf.  The output digits are rounded from it - half to even,
        // with carries - so 9.9999996e-01 prints as 0.1000000E+01; a naive
        // digit shift of %.7E would print 0.9999999E+00 instead.
        std::array<char, 128> buffer{};
        const int written = std::snprintf(buffer.data(), buffer.size(), "%.40e", magnitude);
        const std::string expanded =
            (written > 0 && written < static_cast<int>(buffer.size()))
                ? std::string(buffer.data())
                : std::string();
        const std::size_t dot = expanded.find('.');
        const std::size_t marker = expanded.find('e');
        const std::size_t fractionLength = dot == std::string::npos || marker == std::string::npos
            ? 0U
            : marker - dot - 1U;
        if (dot == std::string::npos || marker == std::string::npos || dot != 1U
            || fractionLength < digitsWanted + 1U) {
            return std::string(columns, '*');  // unreachable for a finite magnitude
        }
        const std::string fraction = expanded.substr(dot + 1U, fractionLength);
        digits = expanded.substr(0U, 1U) + fraction.substr(0U, digitsWanted - 1U);
        const std::string tail = fraction.substr(digitsWanted - 1U);  // the discarded rest
        bool roundUp = false;
        bool carried = false;
        if (tail[0] > '5') {
            roundUp = true;
        } else if (tail[0] == '5') {
            roundUp = tail.find_first_not_of('0', 1U) != std::string::npos
                || (digits[digitsWanted - 1U] - '0') % 2 == 1;  // exactly one half: round half to even
        }
        if (roundUp) {
            std::size_t position = digits.size();  // one past the last kept digit
            while (position > 0U && digits[position - 1U] == '9') {
                digits[position - 1U] = '0';
                --position;
            }
            if (position == 0U) {
                digits = std::string(digitsWanted, '0');
                digits[0] = '1';  // 0.9999996 -> 0.1000000, exponent bumped
                carried = true;
            } else {
                ++digits[position - 1U];
            }
        }
        exponent = std::stoi(expanded.substr(marker + 1U)) + 1;
        if (carried) {
            ++exponent;
        }
    }
    std::string text;
    text.push_back(negative ? '-' : ' ');
    text += "0.";
    text += digits;
    text += 'E';
    if (exponent < 0) {
        text += '-';
    } else {
        text += '+';
    }
    const int magnitude10 = exponent < 0 ? -exponent : exponent;
    if (magnitude10 < 10) {
        text += '0';
    }
    text += std::to_string(magnitude10);
    if (text.size() > columns) {
        return std::string(columns, '*');  // overflow fills the field with asterisks
    }
    if (text.size() < columns) {
        text.insert(0U, columns - text.size(), ' ');
    }
    return text;
}

// --------------------------------------------------------------------- records

std::string NumericFormat::headerLine(const Result& result, const Coupling& coupling) {
    // The header record: " CG(", then the doubled j1, j2, j3 as 4-column
    // integers each followed by "/2", two blanks, then the doubled m1, m2 and
    // mc as 4-column integers each followed by "/2" and a final ")", then the
    // 16-column double field, "  IND=" and the 2-column status code.
    const std::int64_t mc = coupling.m3();  // ma + mb, 64-bit like Coupling
    std::string line = " CG(";
    line += integer(coupling.j1, 4);
    line += "/2";
    line += integer(coupling.j2, 4);
    line += "/2";
    line += integer(coupling.j3, 4);
    line += "/2";
    line += "  ";  // two blanks
    line += integer(coupling.m1, 4);
    line += "/2";
    line += integer(coupling.m2, 4);
    line += "/2";
    line += integer(mc, 4);
    line += "/2)";
    line += real(result.value);
    line += "  IND=";
    line += integer(result.ind(), 2);
    return line;
}

std::string NumericFormat::decompositionLine(const Result& result) {
    // The decomposition record: " = (", an 11-column numerator, "/", a
    // 10-column denominator, ")/SQRT(", a 10-column radicand, ")".
    std::string line = " = (";
    line += integer(result.numerator, 11);
    line += '/';
    line += integer(result.denominator, 10);
    line += ")/SQRT(";
    line += integer(result.radicand, 10);
    line += ')';
    return line;
}

std::vector<std::string> NumericFormat::traceLines(const Result& result) {
    const Trace& trace = result.trace;
    std::vector<std::string> fields;
    if (!trace.numeratorLimbs.empty()) {
        // The numerator limbs, most significant first, one 5-column field
        // each: the top field carries the overall sign, every lower limb is
        // zero-padded.
        const bool negative = trace.numeratorSign == Sign::Negative;
        fields.reserve(trace.numeratorLimbs.size());
        for (std::size_t index = trace.numeratorLimbs.size(); index-- > 0U;) {
            const long long limb = trace.numeratorLimbs[index];
            if (index + 1U == trace.numeratorLimbs.size()) {
                fields.push_back(integer(negative ? -limb : limb, 5));
            } else {
                fields.push_back(RecordFields::limbField(trace.numeratorLimbs[index]));
            }
        }
    }
    std::vector<std::string> lines = RecordFields::chunkedRecords(fields);
    for (std::size_t start = 0; start < trace.exponents.size(); start += 10U) {
        std::string line = " ";
        const std::size_t end = std::min(start + 10U, trace.exponents.size());
        for (std::size_t index = start; index < end; ++index) {
            line += integer(trace.exponents[index], 6);
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

std::string NumericFormat::errorLine(StopCode code) {
    // The capacity-error record, e.g.
    // " cg: capacity limit exceeded (stop code 94)".
    std::string line = " cg: capacity limit exceeded (stop code ";
    line += std::to_string(toCode(code));
    line += ')';
    return line;
}

}  // namespace cg
