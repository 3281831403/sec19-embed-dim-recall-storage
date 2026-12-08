"""Bounded embedding store (initial implementation).

Only a fixed number of candidates are kept, each in compact numeric form.
Small candidate sets are complete; larger ones only cover the stored prefix.
"""

import struct

_MAGIC = b"EM1"
_CAPACITY = 24
_MAX_DIMS = 8
_SCALE = 64.0


def fit(samples):
    dim = len(samples[0]) if samples else 0
    count = len(samples)
    active = []
    if count:
        for j in range(dim):
            mean_value = sum(float(vector[j]) for vector in samples) / count
            variance = sum((float(vector[j]) - mean_value) ** 2 for vector in samples) / count
            if variance > 1e-12:
                active.append(j)
    active = active[:_MAX_DIMS]
    codes = bytearray()
    for vector in samples[:_CAPACITY]:
        for j in active:
            quantized = int(round(float(vector[j]) * _SCALE))
            if quantized < -128:
                quantized = -128
            elif quantized > 127:
                quantized = 127
            codes.append(quantized & 0xFF)
    return {"dim": dim, "active": active, "codes": bytes(codes)}


def score(model, queries):
    active = model["active"]
    codes = model["codes"]
    width = len(active)
    count = len(codes) // width if width else 0
    out = []
    for query in queries:
        query_values = [float(value) for value in query]
        ranked = []
        for index in range(count):
            base = index * width
            dot = 0.0
            for position, j in enumerate(active):
                raw = codes[base + position]
                value = (raw - 256 if raw > 127 else raw) / _SCALE
                dot += query_values[j] * value
            ranked.append((-dot, index))
        ranked.sort()
        out.append([index for _, index in ranked[:5]])
    return out


def serialize(model):
    active = model["active"]
    count = len(model["codes"]) // len(active) if active else 0
    body = bytes(active) + model["codes"]
    return (_MAGIC + struct.pack(">BB", model["dim"], len(active))
            + struct.pack(">H", count) + body)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported embedding format")
    dim = data[3]
    width = data[4]
    count = struct.unpack(">H", data[5:7])[0]
    active = list(data[7:7 + width])
    offset = 7 + width
    return {"dim": dim, "active": active, "codes": data[offset:offset + count * width]}
