"""Turns the downloaded handwriting model into the number formats that small ARM servers read fastest.

    python -m ocr_service.shrink FROM TO eyes|model

Same model, other storage. On a two-core Neoverse-N1 a picture takes a third of the time
(docs/bench-results.md). Needs the package gguf, which only the installer adds, for this one step.
"""

import os
import sys

import numpy as np


def convert(source, target, part):
    from gguf import GGMLQuantizationType as Q, GGUFReader, GGUFValueType, GGUFWriter
    from gguf.quants import dequantize, quantize

    to = {"eyes": Q.Q8_0, "model": Q.Q4_0}[part]
    old = GGUFReader(source)
    new = GGUFWriter(target + ".part", old.fields["general.architecture"].contents())
    for key, field in old.fields.items():
        if not key.startswith("GGUF.") and key != "general.architecture":
            inner = field.types[-1] if field.types[0] == GGUFValueType.ARRAY else None
            new.add_key_value(key, field.contents(), field.types[0], inner)
    for t in old.tensors:
        # Only the big matrices; everything else is small or needs its precision.
        if len(t.shape) == 2 and (t.tensor_type == Q.F16 if part == "eyes" else t.name.startswith("blk.")):
            numbers = np.asarray(t.data, np.float32) if t.tensor_type == Q.F16 else dequantize(t.data, t.tensor_type)
            new.add_tensor(t.name, quantize(numbers, to), raw_dtype=to)
        else:
            new.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    new.write_header_to_file()
    new.write_kv_data_to_file()
    new.write_tensors_to_file()
    new.close()
    os.chmod(target + ".part", 0o644)
    os.replace(target + ".part", target)


if __name__ == "__main__":
    convert(*sys.argv[1:4])
