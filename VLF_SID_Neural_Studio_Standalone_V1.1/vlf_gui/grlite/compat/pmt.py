# SPDX-License-Identifier: AGPL-3.0-only
# Part of RadioScope - Copyright (C) 2026 Andrew Thornett. GNU AGPL-3.0: see LICENSE.txt and LICENSING.txt.
"""Minimal stand-in for GNU Radio's pmt module (polymorphic types).

Covers what the embedded blocks use (intern, cons/car/cdr, from_float/double,
to_python, ...) plus deserialisation of the common types so the FRO ZeroMQ
command port still works."""
import struct


class _Pmt(object):
    __slots__ = ()


class Symbol(_Pmt):
    __slots__ = ('name',)

    def __init__(self, name):
        self.name = str(name)

    def __eq__(self, o):
        return isinstance(o, Symbol) and o.name == self.name

    def __hash__(self):
        return hash(('sym', self.name))

    def __repr__(self):
        return self.name


class Pair(_Pmt):
    __slots__ = ('car', 'cdr')

    def __init__(self, a, b):
        self.car, self.cdr = a, b

    def __repr__(self):
        return '(%r . %r)' % (self.car, self.cdr)


class Value(_Pmt):
    __slots__ = ('v',)

    def __init__(self, v):
        self.v = v

    def __eq__(self, o):
        return isinstance(o, Value) and o.v == self.v

    def __hash__(self):
        return hash(('val', repr(self.v)))

    def __repr__(self):
        return repr(self.v)


class _Nil(_Pmt):
    def __repr__(self):
        return '()'


PMT_NIL = _Nil()
PMT_T = Value(True)
PMT_F = Value(False)
PMT_EOF = Symbol('EOF')


def intern(s):
    return Symbol(s)


string_to_symbol = intern


def symbol_to_string(p):
    return p.name if isinstance(p, Symbol) else str(to_python(p))


def is_symbol(p):
    return isinstance(p, Symbol)


def cons(a, b):
    return Pair(a, b)


def car(p):
    return p.car


def cdr(p):
    return p.cdr


def is_pair(p):
    return isinstance(p, Pair)


def is_null(p):
    return p is PMT_NIL


def eq(a, b):
    return a == b


equal = eq


def from_float(x):
    return Value(float(x))


from_double = from_float


def from_long(x):
    return Value(int(x))


from_uint64 = from_long


def from_bool(x):
    return Value(bool(x))


def to_double(p):
    return float(to_python(p))


to_float = to_double


def to_long(p):
    return int(to_python(p))


def to_bool(p):
    return bool(to_python(p))


def is_number(p):
    return isinstance(p, Value) and isinstance(p.v, (int, float, complex)) and not isinstance(p.v, bool)


def is_real(p):
    return isinstance(p, Value) and isinstance(p.v, float)


def is_integer(p):
    return isinstance(p, Value) and isinstance(p.v, int) and not isinstance(p.v, bool)


def is_dict(p):
    return isinstance(p, Value) and isinstance(p.v, dict)


def make_dict():
    return Value({})


def dict_add(d, k, v):
    nd = dict(d.v)
    nd[k] = v
    return Value(nd)


def dict_ref(d, k, default):
    return d.v.get(k, default)


def dict_items(d):
    return [Pair(k, v) for k, v in d.v.items()]


def to_python(p):
    if isinstance(p, Symbol):
        return p.name
    if isinstance(p, Value):
        v = p.v
        if isinstance(v, dict):
            return {to_python(k): to_python(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return type(v)(to_python(x) if isinstance(x, _Pmt) else x for x in v)
        return v
    if isinstance(p, Pair):
        return (to_python(p.car), to_python(p.cdr))
    if p is PMT_NIL:
        return None
    return p


def to_pmt(x):
    if isinstance(x, _Pmt):
        return x
    if x is None:
        return PMT_NIL
    if isinstance(x, str):
        return Symbol(x)
    if isinstance(x, tuple) and len(x) == 2:
        return Pair(to_pmt(x[0]), to_pmt(x[1]))
    if isinstance(x, dict):
        return Value({to_pmt(k): to_pmt(v) for k, v in x.items()})
    return Value(x)


from_python = to_pmt


# ------------------------------------------------------------- serialisation
# Type tags used by GNU Radio's pmt_serialize (enough for command messages).
_TRUE, _FALSE, _SYMBOL, _INT32, _DOUBLE, _COMPLEX, _NULL, _PAIR, _VECTOR, _DICT, \
    _UNIFORM, _UINT64, _TUPLE, _INT64 = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0x0a, 0x0b, 0x0c, 0x0d


def _des(b, i):
    t = b[i]
    i += 1
    if t == _TRUE:
        return PMT_T, i
    if t == _FALSE:
        return PMT_F, i
    if t == _NULL:
        return PMT_NIL, i
    if t == _SYMBOL:
        n = struct.unpack('>H', b[i:i + 2])[0]
        return Symbol(b[i + 2:i + 2 + n].decode('utf-8', 'replace')), i + 2 + n
    if t == _INT32:
        return Value(struct.unpack('>i', b[i:i + 4])[0]), i + 4
    if t == _UINT64:
        return Value(struct.unpack('>Q', b[i:i + 8])[0]), i + 8
    if t == _INT64:
        return Value(struct.unpack('>q', b[i:i + 8])[0]), i + 8
    if t == _DOUBLE:
        return Value(struct.unpack('>d', b[i:i + 8])[0]), i + 8
    if t == _COMPLEX:
        re, im = struct.unpack('>dd', b[i:i + 16])
        return Value(complex(re, im)), i + 16
    if t == _PAIR:
        a, i = _des(b, i)
        c, i = _des(b, i)
        return Pair(a, c), i
    if t in (_VECTOR, _TUPLE):
        n = struct.unpack('>I', b[i:i + 4])[0] if t == _VECTOR else b[i]
        i += 4 if t == _VECTOR else 1
        items = []
        for _ in range(n):
            x, i = _des(b, i)
            items.append(x)
        return Value(tuple(items)), i
    if t == _DICT:
        d = {}
        while i < len(b) and b[i] == _PAIR:
            kv, i = _des(b, i)
            d[kv.car] = kv.cdr
        return Value(d), i
    raise ValueError('pmt type %d not supported' % t)


def deserialize_str(s):
    if isinstance(s, str):
        s = s.encode('latin-1')
    return _des(bytearray(s), 0)[0]


def _ser(p):
    if p is PMT_NIL:
        return bytes([_NULL])
    if isinstance(p, Symbol):
        e = p.name.encode('utf-8')
        return bytes([_SYMBOL]) + struct.pack('>H', len(e)) + e
    if isinstance(p, Pair):
        return bytes([_PAIR]) + _ser(p.car) + _ser(p.cdr)
    if isinstance(p, Value):
        v = p.v
        if v is True:
            return bytes([_TRUE])
        if v is False:
            return bytes([_FALSE])
        if isinstance(v, int):
            return bytes([_INT64]) + struct.pack('>q', v)
        if isinstance(v, float):
            return bytes([_DOUBLE]) + struct.pack('>d', v)
    raise ValueError('cannot serialise %r' % (p,))


def serialize_str(p):
    return _ser(p)
