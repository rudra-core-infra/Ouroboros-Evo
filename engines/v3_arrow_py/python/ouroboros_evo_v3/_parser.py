"""Recursive-descent filter expression parser lowering directly to V3ExprSpec DAG."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ._abi import (
    OURO_V3_MAX_DAG_NODES,
    OURO_V3_MAX_LITERAL_LEN,
    OURO_V3_MAX_PREDS,
    OURO_V3_MAX_STR_IN_SET,
    OURO_V3_NODE_AND,
    OURO_V3_NODE_LEAF,
    OURO_V3_NODE_NOT,
    OURO_V3_NODE_OR,
    OURO_V3_NODE_TRUE,
    OURO_V3_OP_EQ,
    OURO_V3_OP_GE,
    OURO_V3_OP_GT,
    OURO_V3_OP_IS_NOT_NULL,
    OURO_V3_OP_IS_NULL,
    OURO_V3_OP_LE,
    OURO_V3_OP_LT,
    OURO_V3_OP_NE,
    OURO_V3_OP_STR_EQ,
    OURO_V3_OP_STR_IN_SET,
    OURO_V3_OP_STR_NE,
    OURO_V3_OP_STR_PREFIX,
    V3ExprSpec,
)


@dataclass
class Token:
    kind: str
    value: object


def _tokenize(text: str) -> List[Token]:
    tokens: List[Token] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
            continue
        if text[i : i + 2] in ("==", "!=", "<=", ">="):
            tokens.append(Token("OP", text[i : i + 2]))
            i += 2
            continue
        if ch in ("<", ">"):
            tokens.append(Token("OP", ch))
            i += 1
            continue
        if ch in ("(", ")", ",", "&", "|", "~"):
            tokens.append(Token(ch, ch))
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            buf = []
            while i < n and text[i] != quote:
                if text[i] == "\\" and i + 1 < n:
                    i += 1
                buf.append(text[i])
                i += 1
            if i >= n or text[i] != quote:
                raise ValueError(f"Unterminated string literal at pos {i}")
            i += 1
            tokens.append(Token("STR", "".join(buf)))
            continue
        if ch.isdigit() or (ch in ("-", "+") and i + 1 < n and (text[i + 1].isdigit() or text[i + 1] == ".")):
            start = i
            i += 1
            is_float = False
            while i < n and (text[i].isdigit() or text[i] in (".", "e", "E", "+", "-")):
                if text[i] in (".", "e", "E"):
                    is_float = True
                if text[i] in ("+", "-") and text[i - 1] not in ("e", "E"):
                    break
                i += 1
            raw = text[start:i]
            tokens.append(Token("NUM", float(raw) if is_float else int(raw)))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (text[i].isalnum() or text[i] == "_"):
                i += 1
            word = text[start:i]
            up = word.upper()
            if up in ("AND", "OR", "NOT", "IS", "NULL", "IN", "LIKE", "NAN", "INF"):
                tokens.append(Token("KW", up))
            else:
                tokens.append(Token("IDENT", word))
            continue
        raise ValueError(f"Unexpected character {ch!r} in filter expression at pos {i}")
    tokens.append(Token("EOF", None))
    return tokens


class _Parser:
    def __init__(self, tokens: List[Token], col_map: Dict[str, Tuple[int, str]], spec: V3ExprSpec) -> None:
        self.tokens = tokens
        self.pos = 0
        self.col_map = col_map
        self.spec = spec

    def peek(self) -> Token:
        return self.tokens[self.pos]

    def consume(self, kind: Optional[str] = None, value: Optional[object] = None) -> Token:
        tok = self.tokens[self.pos]
        if kind is not None and tok.kind != kind:
            raise ValueError(f"Expected {kind}, got {tok.kind} ({tok.value!r})")
        if value is not None and tok.value != value:
            raise ValueError(f"Expected {value!r}, got {tok.value!r}")
        self.pos += 1
        return tok

    def _add_node(self, op: int, lhs: int = 0, rhs: int = 0) -> int:
        idx = self.spec.num_nodes
        if idx >= OURO_V3_MAX_DAG_NODES:
            raise ValueError(f"Filter expression exceeds max DAG nodes ({OURO_V3_MAX_DAG_NODES})")
        self.spec.nodes[idx].op = op
        self.spec.nodes[idx].lhs = lhs
        self.spec.nodes[idx].rhs = rhs
        self.spec.num_nodes = idx + 1
        return idx

    def _add_leaf(self, col_name: str, op: int,
                  lo_i: int = 0, hi_i: int = 0,
                  lo_f: float = 0.0, hi_f: float = 0.0,
                  lits: Optional[List[str]] = None) -> int:
        if col_name not in self.col_map:
            raise KeyError(f"Unknown column {col_name!r}; available: {sorted(self.col_map)}")
        col_idx, _ = self.col_map[col_name]
        pi = self.spec.num_preds
        if pi >= OURO_V3_MAX_PREDS:
            raise ValueError(f"Filter expression exceeds max predicates ({OURO_V3_MAX_PREDS})")
        self.spec.pred_col[pi] = col_idx
        self.spec.pred_op[pi] = op
        self.spec.pred_lo_i64[pi] = lo_i
        self.spec.pred_hi_i64[pi] = hi_i
        self.spec.pred_lo_f64[pi] = lo_f
        self.spec.pred_hi_f64[pi] = hi_f
        if lits is not None:
            if len(lits) == 0 or len(lits) > OURO_V3_MAX_STR_IN_SET:
                raise ValueError(f"String literal set size must be 1..{OURO_V3_MAX_STR_IN_SET}")
            arg = self.spec.pred_str[pi]
            arg.num_literals = len(lits)
            for li, s in enumerate(lits):
                raw = s.encode("utf-8")
                if len(raw) > OURO_V3_MAX_LITERAL_LEN:
                    raise ValueError(f"String literal exceeds {OURO_V3_MAX_LITERAL_LEN} bytes")
                arg.lit_lens[li] = len(raw)
                for bi, b in enumerate(raw):
                    arg.lits[li][bi] = b
        self.spec.num_preds = pi + 1
        return self._add_node(OURO_V3_NODE_LEAF, pi, 0)

    def parse(self) -> int:
        root = self.parse_or()
        self.consume("EOF")
        return root

    def parse_or(self) -> int:
        node = self.parse_and()
        while self.peek().kind == "|" or (self.peek().kind == "KW" and self.peek().value == "OR"):
            self.consume()
            rhs = self.parse_and()
            node = self._add_node(OURO_V3_NODE_OR, node, rhs)
        return node

    def parse_and(self) -> int:
        node = self.parse_not()
        while self.peek().kind == "&" or (self.peek().kind == "KW" and self.peek().value == "AND"):
            self.consume()
            rhs = self.parse_not()
            node = self._add_node(OURO_V3_NODE_AND, node, rhs)
        return node

    def parse_not(self) -> int:
        if self.peek().kind == "~" or (self.peek().kind == "KW" and self.peek().value == "NOT"):
            self.consume()
            child = self.parse_not()
            return self._add_node(OURO_V3_NODE_NOT, child, 0)
        return self.parse_primary()

    def _read_number(self) -> float | int:
        tok = self.peek()
        if tok.kind == "NUM":
            self.consume()
            return tok.value  # type: ignore[return-value]
        if tok.kind == "KW" and tok.value == "NAN":
            self.consume()
            return math.nan
        if tok.kind == "KW" and tok.value == "INF":
            self.consume()
            return math.inf
        raise ValueError(f"Expected numeric literal, got {tok.kind} ({tok.value!r})")

    def parse_primary(self) -> int:
        if self.peek().kind == "(":
            self.consume("(")
            node = self.parse_or()
            self.consume(")")
            return node

        col_tok = self.consume("IDENT")
        col_name = str(col_tok.value)
        if col_name not in self.col_map:
            raise KeyError(f"Unknown column {col_name!r}; available: {sorted(self.col_map)}")
        _, col_type = self.col_map[col_name]

        tok = self.peek()
        if tok.kind == "KW" and tok.value == "IS":
            self.consume()
            is_not = False
            if self.peek().kind == "KW" and self.peek().value == "NOT":
                self.consume()
                is_not = True
            self.consume("KW", "NULL")
            return self._add_leaf(col_name, OURO_V3_OP_IS_NOT_NULL if is_not else OURO_V3_OP_IS_NULL)

        if tok.kind == "KW" and tok.value == "LIKE":
            self.consume()
            pat = str(self.consume("STR").value)
            if col_type != "str":
                raise TypeError(f"LIKE only supported on string column {col_name!r}")
            if not pat.endswith("%") or "%" in pat[:-1]:
                raise ValueError(f"Only prefix LIKE 'foo%' is supported in v3.3, got {pat!r}")
            return self._add_leaf(col_name, OURO_V3_OP_STR_PREFIX, lits=[pat[:-1]])

        if tok.kind == "KW" and tok.value == "IN":
            self.consume()
            self.consume("(")
            lits: List[str] = []
            while True:
                lits.append(str(self.consume("STR").value))
                if self.peek().kind == ",":
                    self.consume(",")
                else:
                    break
            self.consume(")")
            if col_type != "str":
                raise TypeError(f"String IN (...) only supported on string column {col_name!r}")
            return self._add_leaf(col_name, OURO_V3_OP_STR_IN_SET, lits=lits)

        if tok.kind != "OP":
            raise ValueError(f"Expected operator after column {col_name!r}, got {tok.kind} ({tok.value!r})")
        op_str = str(self.consume("OP").value)

        if col_type == "str":
            val = str(self.consume("STR").value)
            if op_str == "==":
                return self._add_leaf(col_name, OURO_V3_OP_STR_EQ, lits=[val])
            if op_str == "!=":
                return self._add_leaf(col_name, OURO_V3_OP_STR_NE, lits=[val])
            raise ValueError(f"Unsupported string operator {op_str!r}")

        num = self._read_number()
        op_map = {
            "==": OURO_V3_OP_EQ,
            "!=": OURO_V3_OP_NE,
            "<": OURO_V3_OP_LT,
            "<=": OURO_V3_OP_LE,
            ">": OURO_V3_OP_GT,
            ">=": OURO_V3_OP_GE,
        }
        op_code = op_map[op_str]
        if col_type == "i32":
            iv = int(num)
            return self._add_leaf(col_name, op_code, lo_i=iv, hi_i=iv, lo_f=float(iv), hi_f=float(iv))
        fv = float(num)
        return self._add_leaf(col_name, op_code, lo_i=0, hi_i=0, lo_f=fv, hi_f=fv)


def compile_where_into_spec(where: Optional[str], col_map: Dict[str, Tuple[int, str]], spec: V3ExprSpec) -> None:
    if where is None or where.strip() == "":
        spec.num_preds = 0
        spec.num_nodes = 1
        spec.root_node = 0
        spec.nodes[0].op = OURO_V3_NODE_TRUE
        spec.nodes[0].lhs = 0
        spec.nodes[0].rhs = 0
        return
    tokens = _tokenize(where)
    parser = _Parser(tokens, col_map, spec)
    spec.root_node = parser.parse()
