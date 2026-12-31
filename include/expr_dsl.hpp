// Ouroboros-Evo v1.0.0 — Zero-Dependency Expression DSL Parser
// Compiles C-style integer/bitwise/ternary expressions over f0..f7 into verified OuroProgram DAGs.
//
// Supported grammar (standard C operator precedence, lowest to highest):
//   ternary  := bitor ('?' expr ':' ternary)?
//   bitor    := bitxor ('|' bitxor)*
//   bitxor   := bitand ('^' bitand)*
//   bitand   := equality ('&' equality)*
//   equality := relational (('==' | '!=') relational)*
//   relational := shift ('>' shift)*
//   shift    := additive (('<<' | '>>') additive)*
//   additive := multiplicative (('+' | '-') multiplicative)*
//   multiplicative := unary ('*' unary)*
//   unary    := ('~' | '-' | '+') unary | primary
//   primary  := 'f'[0-7] | int32_literal (dec or 0x hex) | '(' expr ')'

#ifndef OUROBOROS_EVO_EXPR_DSL_HPP
#define OUROBOROS_EVO_EXPR_DSL_HPP

#include "ir.h"

#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace ouro::evo3::dsl {

struct ParseResult {
    bool ok = false;
    OuroProgram prog{};
    std::string error;
    size_t error_pos = 0;
};

class Parser {
public:
    explicit Parser(const char* src) : s_(src ? src : ""), len_(s_.size()) {}

    ParseResult parse() {
        ParseResult res;
        if (len_ == 0) {
            return fail(res, "empty expression");
        }
        skip_ws();
        if (pos_ >= len_) {
            return fail(res, "empty expression");
        }

        const int root = parse_ternary();
        if (root < 0 || !err_.empty()) {
            return fail(res, err_.empty() ? "invalid expression" : err_);
        }
        skip_ws();
        if (pos_ != len_) {
            return fail(res, std::string("unexpected trailing token near '") + s_.substr(pos_, 16) + "'");
        }
        if (insns_.size() >= OURO_MAX_INSNS) {
            return fail(res, "expression exceeds OURO_MAX_INSNS (64) including RET");
        }
        insns_.push_back(OuroInsn{OP_RET, static_cast<uint8_t>(root), 0, 0, 0});

        OuroProgram prog{};
        prog.num_insns = static_cast<uint32_t>(insns_.size());
        std::memcpy(prog.insns, insns_.data(), insns_.size() * sizeof(OuroInsn));
        const int rc = ouro_finalize_program(&prog);
        if (rc != OURO_OK) {
            return fail(res, "ouro_finalize_program rejected DAG (rc=" + std::to_string(rc) + ")");
        }
        res.ok = true;
        res.prog = prog;
        return res;
    }

private:
    std::string s_;
    size_t len_ = 0;
    size_t pos_ = 0;
    std::vector<OuroInsn> insns_;
    std::string err_;
    int field_node_[OURO_NUM_FIELDS] = {-1, -1, -1, -1, -1, -1, -1, -1};
    int zero_node_ = -1;

    ParseResult fail(ParseResult& res, const std::string& msg) {
        res.ok = false;
        res.error = msg;
        res.error_pos = pos_;
        return res;
    }

    int set_err(const std::string& msg) {
        if (err_.empty()) err_ = msg;
        return -1;
    }

    void skip_ws() noexcept {
        while (pos_ < len_ && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    bool match_ch(char c) noexcept {
        skip_ws();
        if (pos_ < len_ && s_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool match_str(const char* tok) noexcept {
        skip_ws();
        const size_t n = std::strlen(tok);
        if (pos_ + n <= len_ && s_.compare(pos_, n, tok) == 0) {
            pos_ += n;
            return true;
        }
        return false;
    }

    bool peek_str(const char* tok) noexcept {
        skip_ws();
        const size_t n = std::strlen(tok);
        return (pos_ + n <= len_ && s_.compare(pos_, n, tok) == 0);
    }

    int emit(uint8_t op, uint8_t s0 = 0, uint8_t s1 = 0, uint8_t s2 = 0, int32_t imm = 0) {
        if (insns_.size() >= OURO_MAX_INSNS - 1u) {
            return set_err("expression exceeds OURO_MAX_INSNS (64) limit");
        }
        const int id = static_cast<int>(insns_.size());
        insns_.push_back(OuroInsn{op, s0, s1, s2, imm});
        return id;
    }

    int emit_field(uint32_t idx) {
        if (idx >= OURO_NUM_FIELDS) {
            return set_err("field index out of range (expected f0..f7)");
        }
        if (field_node_[idx] >= 0) return field_node_[idx];
        const int id = emit(OP_LOAD_FIELD, 0, 0, 0, static_cast<int32_t>(idx));
        if (id >= 0) field_node_[idx] = id;
        return id;
    }

    int emit_const(int32_t v) {
        if (v == 0) {
            if (zero_node_ >= 0) return zero_node_;
            const int id = emit(OP_CONST, 0, 0, 0, 0);
            if (id >= 0) zero_node_ = id;
            return id;
        }
        for (size_t i = 0; i < insns_.size(); ++i) {
            if (insns_[i].op == OP_CONST && insns_[i].imm == v) {
                return static_cast<int>(i);
            }
        }
        return emit(OP_CONST, 0, 0, 0, v);
    }

    int parse_ternary() {
        const int cond = parse_bitor();
        if (cond < 0) return -1;
        if (match_ch('?')) {
            const int tv = parse_ternary();
            if (tv < 0) return -1;
            if (!match_ch(':')) return set_err("expected ':' in ternary expression");
            const int fv = parse_ternary();
            if (fv < 0) return -1;
            return emit(OP_SELECT, static_cast<uint8_t>(cond), static_cast<uint8_t>(tv), static_cast<uint8_t>(fv), 0);
        }
        return cond;
    }

    int parse_bitor() {
        int lhs = parse_bitxor();
        if (lhs < 0) return -1;
        while (peek_str("|") && !peek_str("||")) {
            match_ch('|');
            const int rhs = parse_bitxor();
            if (rhs < 0) return -1;
            lhs = emit(OP_OR, static_cast<uint8_t>(lhs), static_cast<uint8_t>(rhs));
            if (lhs < 0) return -1;
        }
        return lhs;
    }

    int parse_bitxor() {
        int lhs = parse_bitand();
        if (lhs < 0) return -1;
        while (match_ch('^')) {
            const int rhs = parse_bitand();
            if (rhs < 0) return -1;
            lhs = emit(OP_XOR, static_cast<uint8_t>(lhs), static_cast<uint8_t>(rhs));
            if (lhs < 0) return -1;
        }
        return lhs;
    }

    int parse_bitand() {
        int lhs = parse_equality();
        if (lhs < 0) return -1;
        while (peek_str("&") && !peek_str("&&")) {
            match_ch('&');
            const int rhs = parse_equality();
            if (rhs < 0) return -1;
            lhs = emit(OP_AND, static_cast<uint8_t>(lhs), static_cast<uint8_t>(rhs));
            if (lhs < 0) return -1;
        }
        return lhs;
    }

    int parse_equality() {
        int lhs = parse_relational();
        if (lhs < 0) return -1;
        for (;;) {
            if (match_str("==")) {
                const int rhs = parse_relational();
                if (rhs < 0) return -1;
                lhs = emit(OP_CMP_EQ, static_cast<uint8_t>(lhs), static_cast<uint8_t>(rhs));
            } else if (match_str("!=")) {
                const int rhs = parse_relational();
                if (rhs < 0) return -1;
                lhs = emit(OP_CMP_NE, static_cast<uint8_t>(lhs), static_cast<uint8_t>(rhs));
            } else {
                break;
            }
            if (lhs < 0) return -1;
        }
        return lhs;
    }

    int parse_relational() {
        int lhs = parse_shift();
        if (lhs < 0) return -1;
        for (;;) {
            if (peek_str(">") && !peek_str(">>") && !peek_str(">=")) {
                match_ch('>');
                const int rhs = parse_shift();
                if (rhs < 0) return -1;
                lhs = emit(OP_CMP_GT, static_cast<uint8_t>(lhs), static_cast<uint8_t>(rhs));
                if (lhs < 0) return -1;
            } else {
                break;
            }
        }
        return lhs;
    }

    int parse_shift() {
        int lhs = parse_additive();
        if (lhs < 0) return -1;
        for (;;) {
            if (match_str("<<")) {
                const int rhs = parse_additive();
                if (rhs < 0) return -1;
                lhs = emit(OP_SHL, static_cast<uint8_t>(lhs), static_cast<uint8_t>(rhs));
            } else if (match_str(">>")) {
                const int rhs = parse_additive();
                if (rhs < 0) return -1;
                lhs = emit(OP_SHR, static_cast<uint8_t>(lhs), static_cast<uint8_t>(rhs));
            } else {
                break;
            }
            if (lhs < 0) return -1;
        }
        return lhs;
    }

    int parse_additive() {
        int lhs = parse_multiplicative();
        if (lhs < 0) return -1;
        for (;;) {
            if (match_ch('+')) {
                const int rhs = parse_multiplicative();
                if (rhs < 0) return -1;
                lhs = emit(OP_ADD, static_cast<uint8_t>(lhs), static_cast<uint8_t>(rhs));
            } else if (match_ch('-')) {
                const int rhs = parse_multiplicative();
                if (rhs < 0) return -1;
                lhs = emit(OP_SUB, static_cast<uint8_t>(lhs), static_cast<uint8_t>(rhs));
            } else {
                break;
            }
            if (lhs < 0) return -1;
        }
        return lhs;
    }

    int parse_multiplicative() {
        int lhs = parse_unary();
        if (lhs < 0) return -1;
        while (match_ch('*')) {
            const int rhs = parse_unary();
            if (rhs < 0) return -1;
            lhs = emit(OP_MUL, static_cast<uint8_t>(lhs), static_cast<uint8_t>(rhs));
            if (lhs < 0) return -1;
        }
        return lhs;
    }

    int parse_unary() {
        skip_ws();
        if (match_ch('~')) {
            const int v = parse_unary();
            if (v < 0) return -1;
            return emit(OP_NOT, static_cast<uint8_t>(v));
        }
        if (match_ch('-')) {
            skip_ws();
            // Fast literal folding so -2147483648 parses directly into OP_CONST
            if (pos_ < len_ && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                uint64_t mag = 0;
                if (!parse_u64_lit(mag)) return -1;
                const uint32_t neg = static_cast<uint32_t>(0u - static_cast<uint32_t>(mag));
                return emit_const(static_cast<int32_t>(neg));
            }
            const int v = parse_unary();
            if (v < 0) return -1;
            const int z = emit_const(0);
            if (z < 0) return -1;
            return emit(OP_SUB, static_cast<uint8_t>(z), static_cast<uint8_t>(v));
        }
        if (match_ch('+')) {
            return parse_unary();
        }
        return parse_primary();
    }

    bool parse_u64_lit(uint64_t& out) {
        skip_ws();
        if (pos_ >= len_ || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            set_err("expected integer literal");
            return false;
        }
        uint64_t v = 0;
        if (s_[pos_] == '0' && pos_ + 1 < len_ && (s_[pos_ + 1] == 'x' || s_[pos_ + 1] == 'X')) {
            pos_ += 2;
            size_t digits = 0;
            while (pos_ < len_ && std::isxdigit(static_cast<unsigned char>(s_[pos_]))) {
                const char c = s_[pos_++];
                uint64_t d = 0;
                if (c >= '0' && c <= '9') d = static_cast<uint64_t>(c - '0');
                else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(c - 'a' + 10);
                else d = static_cast<uint64_t>(c - 'A' + 10);
                if (digits >= 8) {
                    set_err("hex literal exceeds 32 bits");
                    return false;
                }
                v = (v << 4) | d;
                ++digits;
            }
            if (digits == 0) {
                set_err("invalid hex literal");
                return false;
            }
        } else {
            size_t digits = 0;
            while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                const uint64_t d = static_cast<uint64_t>(s_[pos_++] - '0');
                if (v > 429496729ULL || (v == 429496729ULL && d > 5ULL)) {
                    set_err("decimal literal exceeds 32-bit range");
                    return false;
                }
                v = v * 10ULL + d;
                ++digits;
            }
            if (digits == 0) {
                set_err("invalid decimal literal");
                return false;
            }
        }
        out = v;
        return true;
    }

    int parse_primary() {
        skip_ws();
        if (pos_ >= len_) return set_err("unexpected end of expression");
        if (match_ch('(')) {
            const int v = parse_ternary();
            if (v < 0) return -1;
            if (!match_ch(')')) return set_err("expected closing ')'");
            return v;
        }
        if (s_[pos_] == 'f') {
            if (pos_ + 1 < len_ && s_[pos_ + 1] >= '0' && s_[pos_ + 1] <= '7') {
                if (pos_ + 2 < len_ && std::isalnum(static_cast<unsigned char>(s_[pos_ + 2]))) {
                    return set_err("invalid field identifier (expected f0..f7)");
                }
                const uint32_t idx = static_cast<uint32_t>(s_[pos_ + 1] - '0');
                pos_ += 2;
                return emit_field(idx);
            }
            return set_err("invalid field identifier (expected f0..f7)");
        }
        if (std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            uint64_t val = 0;
            if (!parse_u64_lit(val)) return -1;
            return emit_const(static_cast<int32_t>(static_cast<uint32_t>(val)));
        }
        return set_err(std::string("unexpected token near '") + s_.substr(pos_, 12) + "'");
    }
};

inline ParseResult parse_expr(const char* expr) {
    Parser p(expr);
    return p.parse();
}

} // namespace ouro::evo3::dsl

#endif // OUROBOROS_EVO_EXPR_DSL_HPP
