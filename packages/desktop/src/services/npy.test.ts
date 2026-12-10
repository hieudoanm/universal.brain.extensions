import { describe, expect, it } from 'vitest';
import { parseNpy } from './npy';

/** Build a minimal .npy buffer (C-order float32) the way the engine writes it. */
function makeNpy(
  shape: number[],
  data: number[],
  opts: { dtype?: string; version?: 1 | 3 } = {}
): ArrayBuffer {
  const { dtype = '<f4', version = 1 } = opts;
  const shapeStr = `(${shape.join(', ')})`;
  let header = `{'descr': '${dtype}', 'fortran_order': False, 'shape': ${shapeStr}, }`;

  const prefixLen = version === 1 ? 10 : 12;
  const align = version === 1 ? 16 : 64;
  const total = prefixLen + header.length + 1; // +1 for newline
  const pad = (align - (total % align)) % align;
  header = header.padEnd(header.length + pad, ' ') + '\n';

  const headerBytes = new TextEncoder().encode(header);
  const out = new ArrayBuffer(prefixLen + headerBytes.length + data.length * 4);
  const view = new DataView(out);
  const bytes = new Uint8Array(out);

  bytes.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59], 0); // \x93NUMPY
  view.setUint8(6, version);
  view.setUint8(7, 0);
  if (version === 1) {
    view.setUint16(8, headerBytes.length, true);
  } else {
    view.setUint32(8, headerBytes.length, true);
  }
  bytes.set(headerBytes, prefixLen);
  data.forEach((v, i) =>
    view.setFloat32(prefixLen + headerBytes.length + i * 4, v, true)
  );

  return out;
}

describe('parseNpy', () => {
  it('parses a v1 float32 array', () => {
    const buf = makeNpy([2, 3], [1, 2, 3, 4, 5, 6]);
    const { data, shape } = parseNpy(buf);
    expect(shape).toEqual([2, 3]);
    expect(Array.from(data)).toEqual([1, 2, 3, 4, 5, 6]);
  });

  it('parses a v3 header', () => {
    const buf = makeNpy([1, 4], [0.5, -1.5, 2.5, 3.5], { version: 3 });
    const { data, shape } = parseNpy(buf);
    expect(shape).toEqual([1, 4]);
    expect(Array.from(data)).toEqual([0.5, -1.5, 2.5, 3.5]);
  });

  it('rejects non-npy buffers', () => {
    expect(() => parseNpy(new ArrayBuffer(64))).toThrow('not an npy file');
  });

  it('rejects unsupported dtypes', () => {
    const buf = makeNpy([2, 2], [1, 2, 3, 4], { dtype: '<f8' });
    expect(() => parseNpy(buf)).toThrow('unsupported npy dtype');
  });

  it('rejects non-2D shapes', () => {
    const buf = makeNpy([2, 2, 2], new Array(8).fill(0));
    expect(() => parseNpy(buf)).toThrow('expected 2-D array');
  });

  it('rejects headers without a shape', () => {
    const header = "{'descr': '<f4', 'fortran_order': False, }";
    const buf = new ArrayBuffer(10 + header.length + 8);
    const bytes = new Uint8Array(buf);
    bytes.set([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0], 0);
    new DataView(buf).setUint16(8, header.length, true);
    bytes.set(new TextEncoder().encode(header), 10);
    expect(() => parseNpy(buf)).toThrow('could not parse npy shape');
  });

  it('handles single-element arrays', () => {
    const { data, shape } = parseNpy(makeNpy([1, 1], [42]));
    expect(shape).toEqual([1, 1]);
    expect(data[0]).toBe(42);
  });
});
