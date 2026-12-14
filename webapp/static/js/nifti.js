// Client-side NIfTI header reader: instant feedback on dimensions before upload.
// The server re-validates every file with NiBabel; this is only a preview.

async function readHead(file, n) {
  if (!/\.gz$/i.test(file.name)) return new Uint8Array(await file.slice(0, n).arrayBuffer());
  if (!('DecompressionStream' in window)) return null;
  const reader = file.stream().pipeThrough(new DecompressionStream('gzip')).getReader();
  const out = new Uint8Array(n);
  let got = 0;
  try {
    while (got < n) {
      const { value, done } = await reader.read();
      if (done) break;
      const take = Math.min(value.length, n - got);
      out.set(value.subarray(0, take), got);
      got += take;
    }
  } finally {
    reader.cancel().catch(() => {});
  }
  return got >= 348 ? out.subarray(0, got) : out.subarray(0, got);
}

export async function readNiftiHeader(file) {
  let bytes;
  try {
    bytes = await readHead(file, 560);
  } catch (e) {
    throw new Error('File could not be decompressed as gzip.');
  }
  if (bytes === null) return null; // cannot preview in this browser
  if (bytes.length < 348) throw new Error('File is too short to be a NIfTI image.');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const s0 = dv.getInt32(0, true);
  const s0be = dv.getInt32(0, false);

  if (s0 === 348 || s0be === 348) {
    const le = s0 === 348;
    const magic = String.fromCharCode(...bytes.subarray(344, 347));
    if (magic !== 'n+1' && magic !== 'ni1') throw new Error('Missing NIfTI-1 magic string.');
    const ndim = dv.getInt16(40, le);
    if (ndim < 1 || ndim > 7) throw new Error('Invalid dimension count in header.');
    const shape = [], spacing = [];
    for (let i = 1; i <= ndim; i++) shape.push(dv.getInt16(40 + 2 * i, le));
    for (let i = 1; i <= Math.min(ndim, 3); i++) spacing.push(dv.getFloat32(76 + 4 * i, le));
    return { version: 'NIfTI-1', ndim, shape, spacing };
  }
  if ((s0 === 540 || s0be === 540) && bytes.length >= 540) {
    const le = s0 === 540;
    const ndim = Number(dv.getBigInt64(16, le));
    const shape = [], spacing = [];
    for (let i = 1; i <= ndim; i++) shape.push(Number(dv.getBigInt64(16 + 8 * i, le)));
    for (let i = 1; i <= Math.min(ndim, 3); i++) spacing.push(dv.getFloat64(104 + 8 * i, le));
    return { version: 'NIfTI-2', ndim, shape, spacing };
  }
  throw new Error('Not a NIfTI-1 or NIfTI-2 header.');
}
