export interface NpyArray {
  data: Float32Array;
  shape: [number, number];
}

/** Minimal .npy reader for C-order float32 arrays (what the engine writes). */
export function parseNpy(buffer: ArrayBuffer): NpyArray {
  const view = new DataView(buffer);
  const magic = String.fromCharCode(...new Uint8Array(buffer, 0, 6));
  if (magic !== '\x93NUMPY') throw new Error('not an npy file');

  const major = view.getUint8(6);
  const headerLen =
    major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const headerStart = major === 1 ? 10 : 12;
  const header = new TextDecoder().decode(
    new Uint8Array(buffer, headerStart, headerLen)
  );

  const descr = /'descr':\s*'([^']+)'/.exec(header)?.[1];
  if (descr !== '<f4') throw new Error(`unsupported npy dtype: ${descr}`);
  const shapeMatch = /'shape':\s*\(([^)]*)\)/.exec(header);
  if (!shapeMatch) throw new Error('could not parse npy shape');
  const shape = shapeMatch[1]
    .split(',')
    .map((s) => parseInt(s.trim(), 10))
    .filter((n) => !Number.isNaN(n)) as [number, number];
  if (shape.length !== 2)
    throw new Error(`expected 2-D array, got ${shape.length}-D`);

  const dataStart = headerStart + headerLen;
  const data = new Float32Array(buffer, dataStart, shape[0] * shape[1]);
  return { data, shape };
}
