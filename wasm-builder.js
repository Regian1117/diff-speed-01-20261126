// WebAssembly SIMD (v128) + Bulk Memory generator for streaming exact makefun-diff (v3).
// Exports solveOne(pos, avail, caseIdx, scratchBase, outBase, outEnd) -> outLen (or < 0),
// writing nextPos to i32[scratchBase + RES_NEXT_POS].
// Uses a compact 8 MiB fixed layout (3.5 MiB sliding input + 3.06 MiB scratch + 1.5 MiB output)
// with interleaved idMeta[id], mask-drain scanOld, 64B SIMD block-sync scanNew, and v128 emit.

const NEG = -1073741824;
const CONTEXT = 3;

export const IN_CAP = 3670016;          // 3.5 MiB sliding input buffer
export const SCRATCH_BASE = IN_CAP + 64; // 3,670,080 (64B pad past IN_CAP)
export const RES_NEXT_POS = 0;          // i32 offset inside scratchBase

export const MAX_LINES = 65536;
export const HT_SIZE = 65536;
export const HT_MASK = HT_SIZE - 1;
export const MAX_UNIQUE = 49000;
export const MAX_D = 8192;
export const MAX_TRACE = 131072;
export const MAX_SNAKES = 32768;
export const MAX_CH = 16384;

export const SCRATCH_BYTES =
  64 +                     // header (RES_NEXT_POS at +0, +8..15 tmpSpan)
  HT_SIZE * 8 +            // ht: 512 KB
  2 * MAX_LINES * 4 +      // aOff, bOff (u32): 512 KB
  4 * MAX_LINES * 2 +      // aLen, aId, bLen, bId (u16): 512 KB
  512 * 1024 +             // ovl: Phase A idMeta[id] {u32 off, u16 len, u16 firstOld} / Phase B {Ap,Bp,mapA,mapB}
  4 * MAX_LINES * 2 +      // uPrefA, uPrefB, cntA, cntB (u16): 512 KB
  (2 * MAX_D) * 4 +        // V (i32): 64 KB
  (2 * MAX_D) * 4 +        // trOff, trK0 (i32): 64 KB
  MAX_TRACE * 2 +          // trData (u16): 256 KB
  MAX_SNAKES * 2 +         // snakes (u16): 64 KB
  (4 * MAX_CH) * 2;        // chO, chP, chDels, chIns (u16): 128 KB

export const OUT_BASE = (SCRATCH_BASE + SCRATCH_BYTES + 64) & ~63;
export const OUT_CAP = 1572864;         // 1.5 MiB single-case output buffer
export const TOTAL_BYTES = OUT_BASE + OUT_CAP;

const T_I32 = 0x7f;
const T_V128 = 0x7b;
const VOID = 0x40;

function uleb(v) {
  v = v >>> 0;
  const o = [];
  do {
    let b = v & 127;
    v >>>= 7;
    if (v) b |= 128;
    o.push(b);
  } while (v);
  return o;
}

function sleb(v) {
  v = v | 0;
  const o = [];
  let more = true;
  while (more) {
    let b = v & 127;
    v >>= 7;
    const signBit = (b & 64) !== 0;
    if ((v === 0 && !signBit) || (v === -1 && signBit)) more = false;
    else b |= 128;
    o.push(b);
  }
  return o;
}

function sec(id, body) {
  return [id, ...uleb(body.length), ...body];
}

function strBytes(s) {
  const o = [s.length];
  for (let i = 0; i < s.length; i++) o.push(s.charCodeAt(i));
  return o;
}

class FnBuilder {
  constructor(params, results) {
    this.params = params;
    this.results = results;
    this.localTypes = [];
    this.nParams = params.length;
    this.labels = [];
    this.code = [];
  }

  local(type = T_I32) {
    const idx = this.nParams + this.localTypes.length;
    this.localTypes.push(type);
    return idx;
  }

  i32c(n) { this.code.push(0x41, ...sleb(n | 0)); return this; }
  lg(i) { this.code.push(0x20, ...uleb(i)); return this; }
  ls(i) { this.code.push(0x21, ...uleb(i)); return this; }
  lt(i) { this.code.push(0x22, ...uleb(i)); return this; }
  gg(i) { this.code.push(0x23, ...uleb(i)); return this; }
  gs(i) { this.code.push(0x24, ...uleb(i)); return this; }

  ld32(off = 0) { this.code.push(0x28, 0x02, ...uleb(off)); return this; }
  ld32u(off = 0) { this.code.push(0x28, 0x00, ...uleb(off)); return this; }
  ld64u(off = 0) { this.code.push(0x29, 0x00, ...uleb(off)); return this; }
  ld8u(off = 0) { this.code.push(0x2d, 0x00, ...uleb(off)); return this; }
  ld16u(off = 0) { this.code.push(0x2f, 0x01, ...uleb(off)); return this; }
  st32(off = 0) { this.code.push(0x36, 0x02, ...uleb(off)); return this; }
  st32u(off = 0) { this.code.push(0x36, 0x00, ...uleb(off)); return this; }
  st64u(off = 0) { this.code.push(0x37, 0x00, ...uleb(off)); return this; }
  st8(off = 0) { this.code.push(0x3a, 0x00, ...uleb(off)); return this; }
  st16(off = 0) { this.code.push(0x3b, 0x01, ...uleb(off)); return this; }

  vld(off = 0) { this.code.push(0xfd, 0x00, 0x00, ...uleb(off)); return this; }
  vst(off = 0) { this.code.push(0xfd, 0x0b, 0x00, ...uleb(off)); return this; }
  i8splat() { this.code.push(0xfd, 0x0f); return this; }
  i8eq() { this.code.push(0xfd, 0x23); return this; }
  vand() { this.code.push(0xfd, 0x4e); return this; }
  i8alltrue() { this.code.push(0xfd, 0x63); return this; }
  i8bitmask() { this.code.push(0xfd, 0x64); return this; }

  memFill() { this.code.push(0xfc, 0x0b, 0x00); return this; }

  block(name = null, bt = VOID) { this.labels.push(name); this.code.push(0x02, bt); return this; }
  loop(name = null, bt = VOID) { this.labels.push(name); this.code.push(0x03, bt); return this; }
  if_(bt = VOID) { this.labels.push(null); this.code.push(0x04, bt); return this; }
  else_() { this.code.push(0x05); return this; }
  end() { this.labels.pop(); this.code.push(0x0b); return this; }
  _depth(target) {
    if (typeof target === 'number') return target;
    const idx = this.labels.lastIndexOf(target);
    if (idx < 0) throw new Error(`Unknown WASM label: ${target}`);
    return this.labels.length - 1 - idx;
  }
  br(target) { this.code.push(0x0c, ...uleb(this._depth(target))); return this; }
  brIf(target) { this.code.push(0x0d, ...uleb(this._depth(target))); return this; }

  ret() { this.code.push(0x0f); return this; }
  call(f) { this.code.push(0x10, ...uleb(f)); return this; }
  drop() { this.code.push(0x1a); return this; }
  select() { this.code.push(0x1b); return this; }

  eqz() { this.code.push(0x45); return this; }
  eq() { this.code.push(0x46); return this; }
  ne() { this.code.push(0x47); return this; }
  ltS() { this.code.push(0x48); return this; }
  ltU() { this.code.push(0x49); return this; }
  gtS() { this.code.push(0x4a); return this; }
  gtU() { this.code.push(0x4b); return this; }
  leS() { this.code.push(0x4c); return this; }
  leU() { this.code.push(0x4d); return this; }
  geS() { this.code.push(0x4e); return this; }
  geU() { this.code.push(0x4f); return this; }
  ne64() { this.code.push(0x52); return this; }

  ctz() { this.code.push(0x68); return this; }
  add() { this.code.push(0x6a); return this; }
  sub() { this.code.push(0x6b); return this; }
  mul() { this.code.push(0x6c); return this; }
  divU() { this.code.push(0x6e); return this; }
  and() { this.code.push(0x71); return this; }
  or() { this.code.push(0x72); return this; }
  xor() { this.code.push(0x73); return this; }
  shl() { this.code.push(0x74); return this; }
  shrS() { this.code.push(0x75); return this; }
  shrU() { this.code.push(0x76); return this; }

  encodeBody() {
    if (this.labels.length !== 0) throw new Error(`Unclosed WASM blocks: ${this.labels.join(',')}`);
    const groups = [];
    for (const t of this.localTypes) {
      if (groups.length && groups[groups.length - 1][1] === t) groups[groups.length - 1][0]++;
      else groups.push([1, t]);
    }
    const body = [...uleb(groups.length)];
    for (const [c, t] of groups) body.push(...uleb(c), t);
    for (let i = 0; i < this.code.length; i++) body.push(this.code[i]);
    body.push(0x0b);
    return body;
  }
}

export function buildWasmBinary() {
  let nextGlobal = 0;
  const G_HT = nextGlobal++;
  const G_ID_META = nextGlobal++; // interleaved 8B: +0 u32 off, +4 u16 len, +6 u16 firstOld
  const G_NXT = nextGlobal++;
  const G_GEN = nextGlobal++;
  const G_OUT_POS = nextGlobal++;
  const G_OUT_END = nextGlobal++;
  const NUM_GLOBALS = nextGlobal;

  const F_EQ_BYTES = 0;
  const F_FIND_BYTE = 1;
  const F_SKIP_WS = 2;
  const F_SCAN_STR = 3;
  const F_SKIP_VAL = 4;
  const F_WRITE_UINT = 5;
  const F_INTERN = 6;
  const F_SOLVE_ONE = 7;

  const funcs = [];

  // 0: eqBytes(p1, p2, len) -> i32
  {
    const f = new FnBuilder([T_I32, T_I32, T_I32], [T_I32]);
    const p1 = 0, p2 = 1, len = 2;
    const end1 = f.local(), lim = f.local();
    f.lg(p1).lg(len).add().ls(end1);
    f.lg(p1).lg(len).i32c(-16).and().add().ls(lim);
    f.loop('vL').block('vD');
      f.lg(p1).lg(lim).geU().brIf('vD');
      f.lg(p1).vld().lg(p2).vld().i8eq().i8alltrue().eqz().if_().i32c(0).ret().end();
      f.lg(p1).i32c(16).add().ls(p1);
      f.lg(p2).i32c(16).add().ls(p2);
      f.br('vL');
    f.end().end();

    f.lg(p1).i32c(8).add().lg(end1).leU().if_();
      f.lg(p1).ld64u().lg(p2).ld64u().ne64().if_().i32c(0).ret().end();
      f.lg(p1).i32c(8).add().ls(p1);
      f.lg(p2).i32c(8).add().ls(p2);
    f.end();

    f.lg(p1).i32c(4).add().lg(end1).leU().if_();
      f.lg(p1).ld32u().lg(p2).ld32u().ne().if_().i32c(0).ret().end();
      f.lg(p1).i32c(4).add().ls(p1);
      f.lg(p2).i32c(4).add().ls(p2);
    f.end();

    f.loop('bL').block('bD');
      f.lg(p1).lg(end1).geU().brIf('bD');
      f.lg(p1).ld8u().lg(p2).ld8u().ne().if_().i32c(0).ret().end();
      f.lg(p1).i32c(1).add().ls(p1);
      f.lg(p2).i32c(1).add().ls(p2);
      f.br('bL');
    f.end().end();
    f.i32c(1);
    funcs.push(f);
  }

  // 1: findByte(p, end, ch) -> i32 (-1 if not found; requires 16B+ pad after end)
  {
    const f = new FnBuilder([T_I32, T_I32, T_I32], [T_I32]);
    const p = 0, end = 1, ch = 2;
    const pat = f.local(T_V128), m = f.local(), idx = f.local();
    f.lg(ch).i8splat().ls(pat);
    f.loop('fb').block('fbD');
      f.lg(p).lg(end).geU().brIf('fbD');
      f.lg(p).vld().lg(pat).i8eq().i8bitmask().lt(m).if_();
        f.lg(p).lg(m).ctz().add().ls(idx);
        f.lg(idx).lg(end).ltU().if_().lg(idx).ret().end();
        f.i32c(-1).ret();
      f.end();
      f.lg(p).i32c(16).add().ls(p);
      f.br('fb');
    f.end().end();
    f.i32c(-1);
    funcs.push(f);
  }

  // 2: skipWs(p, end) -> i32
  {
    const f = new FnBuilder([T_I32, T_I32], [T_I32]);
    const p = 0, end = 1, c = f.local();
    f.loop('sw').block('swD');
      f.lg(p).lg(end).geU().brIf('swD');
      f.lg(p).ld8u().ls(c);
      f.lg(c).i32c(32).eq()
        .lg(c).i32c(9).eq().or()
        .lg(c).i32c(10).eq().or()
        .lg(c).i32c(13).eq().or().if_();
        f.lg(p).i32c(1).add().ls(p);
        f.br('sw');
      f.end();
    f.end().end();
    f.lg(p);
    funcs.push(f);
  }

  // 3: scanJsonStr(pos, end, outSpanPtr) -> nextPos or -1
  {
    const f = new FnBuilder([T_I32, T_I32, T_I32], [T_I32]);
    const pos = 0, end = 1, outPtr = 2;
    const start = f.local(), p = f.local(), q = f.local(), k = f.local(), bs = f.local();
    f.lg(pos).lg(end).geU().if_().i32c(-1).ret().end();
    f.lg(pos).ld8u().i32c(34).ne().if_().i32c(-1).ret().end();
    f.lg(pos).i32c(1).add().lt(start).ls(p);
    f.loop('sjs');
      f.lg(p).lg(end).i32c(34).call(F_FIND_BYTE).ls(q);
      f.lg(q).i32c(0).ltS().if_().i32c(-1).ret().end();
      f.i32c(0).ls(bs);
      f.lg(q).i32c(1).sub().ls(k);
      f.loop('bsL').block('bsD');
        f.lg(k).lg(start).ltS().brIf('bsD');
        f.lg(k).ld8u().i32c(92).ne().brIf('bsD');
        f.lg(bs).i32c(1).add().ls(bs);
        f.lg(k).i32c(1).sub().ls(k);
        f.br('bsL');
      f.end().end();
      f.lg(bs).i32c(1).and().eqz().if_();
        f.lg(outPtr).lg(start).st32(0);
        f.lg(outPtr).lg(q).st32(4);
        f.lg(q).i32c(1).add().ret();
      f.end();
      f.lg(q).i32c(1).add().ls(p);
      f.br('sjs');
    f.end();
    f.i32c(-1);
    funcs.push(f);
  }

  // 4: skipJsonVal(pos, end, tmpSpanPtr) -> nextPos or -1
  {
    const f = new FnBuilder([T_I32, T_I32, T_I32], [T_I32]);
    const pos = 0, end = 1, tmpPtr = 2;
    const c = f.local(), open = f.local(), close = f.local(), depth = f.local(), ch = f.local(), nxt = f.local();
    f.lg(pos).lg(end).call(F_SKIP_WS).ls(pos);
    f.lg(pos).lg(end).geU().if_().i32c(-1).ret().end();
    f.lg(pos).ld8u().ls(c);
    f.lg(c).i32c(34).eq().if_();
      f.lg(pos).lg(end).lg(tmpPtr).call(F_SCAN_STR).ret();
    f.end();
    f.lg(c).i32c(123).eq().lg(c).i32c(91).eq().or().if_();
      f.lg(c).ls(open);
      f.i32c(125).i32c(93).lg(c).i32c(123).eq().select().ls(close);
      f.i32c(1).ls(depth);
      f.lg(pos).i32c(1).add().ls(pos);
      f.loop('sv').block('svD');
        f.lg(pos).lg(end).geU().lg(depth).i32c(0).leS().or().brIf('svD');
        f.lg(pos).ld8u().ls(ch);
        f.lg(ch).i32c(34).eq().if_();
          f.lg(pos).lg(end).lg(tmpPtr).call(F_SCAN_STR).ls(nxt);
          f.lg(nxt).i32c(0).ltS().if_().i32c(-1).ret().end();
          f.lg(nxt).ls(pos);
        f.else_();
          f.lg(ch).lg(open).eq().if_().lg(depth).i32c(1).add().ls(depth)
          .else_().lg(ch).lg(close).eq().if_().lg(depth).i32c(1).sub().ls(depth).end().end();
          f.lg(pos).i32c(1).add().ls(pos);
        f.end();
        f.br('sv');
      f.end().end();
      f.lg(depth).eqz().if_().lg(pos).ret().end();
      f.i32c(-1).ret();
    f.end();
    f.loop('pr').block('prD');
      f.lg(pos).lg(end).geU().brIf('prD');
      f.lg(pos).ld8u().ls(ch);
      f.lg(ch).i32c(44).eq()
        .lg(ch).i32c(125).eq().or()
        .lg(ch).i32c(93).eq().or()
        .lg(ch).i32c(32).eq().or()
        .lg(ch).i32c(9).eq().or()
        .lg(ch).i32c(10).eq().or()
        .lg(ch).i32c(13).eq().or().brIf('prD');
      f.lg(pos).i32c(1).add().ls(pos);
      f.br('pr');
    f.end().end();
    f.lg(pos);
    funcs.push(f);
  }

  // 5: writeUint(val) -> void
  {
    const f = new FnBuilder([T_I32], []);
    const val = 0;
    const p = f.local(), digits = f.local(), v = f.local(), q = f.local(), nq = f.local();
    f.gg(G_OUT_POS).ls(p);
    f.lg(val).eqz().if_();
      f.lg(p).i32c(48).st8(0);
      f.lg(p).i32c(1).add().gs(G_OUT_POS);
      f.ret();
    f.end();
    f.lg(val).ls(v);
    f.i32c(1).ls(digits);
    f.lg(v).i32c(100000).geU().if_();
      f.lg(v).i32c(10000000).geU().if_();
        f.lg(v).i32c(100000000).geU().if_();
          f.i32c(10).i32c(9).lg(v).i32c(1000000000).geU().select().ls(digits);
        f.else_().i32c(8).ls(digits).end();
      f.else_();
        f.i32c(7).i32c(6).lg(v).i32c(1000000).geU().select().ls(digits);
      f.end();
    f.else_();
      f.lg(v).i32c(100).geU().if_();
        f.lg(v).i32c(1000).geU().if_();
          f.i32c(5).i32c(4).lg(v).i32c(10000).geU().select().ls(digits);
        f.else_().i32c(3).ls(digits).end();
      f.else_();
        f.lg(v).i32c(10).geU().if_().i32c(2).ls(digits).end();
      f.end();
    f.end();
    f.lg(p).lg(digits).add().lt(q).gs(G_OUT_POS);
    f.lg(q).i32c(1).sub().ls(q);
    f.loop('wu').block('wuD');
      f.lg(v).eqz().brIf('wuD');
      f.lg(v).i32c(10).divU().ls(nq);
      f.lg(q).i32c(48).lg(v).lg(nq).i32c(10).mul().sub().add().st8(0);
      f.lg(q).i32c(1).sub().ls(q);
      f.lg(nq).ls(v);
      f.br('wu');
    f.end().end();
    funcs.push(f);
  }

  // 6: internLine(ls, len, isOld, lineIdx) -> id (or -1 if MAX_UNIQUE overflow)
  // Uses interleaved G_ID_META: 8B slot [u32 off (+0), u16 len (+4), u16 firstOld (+6)].
  {
    const f = new FnBuilder([T_I32, T_I32, T_I32, T_I32], [T_I32]);
    const ls = 0, len = 1, isOld = 2, lineIdx = 3;
    const le = f.local(), h = f.local(), q = f.local();
    const slot = f.local(), addr = f.local(), meta = f.local(), gen = f.local();
    const id = f.local(), nxt = f.local(), mPtr = f.local();
    const M1 = -2048144789;
    const FNV = 16777619;

    f.lg(ls).lg(len).add().ls(le);
    f.lg(len).ls(h);
    f.lg(len).i32c(8).geS().if_();
      f.lg(le).i32c(4).sub().ls(q);
      f.lg(h).lg(ls).ld32u().xor().i32c(M1).mul().ls(h);
      f.lg(h).lg(ls).lg(len).i32c(2).shrS().add().ld32u().xor().i32c(M1).mul().ls(h);
      f.lg(h).lg(ls).lg(len).i32c(1).shrS().add().ld32u().xor().i32c(M1).mul().ls(h);
      f.lg(h).lg(q).ld32u().xor().i32c(M1).mul().ls(h);
      f.lg(h).lg(h).i32c(16).shrU().xor().ls(h);
    f.else_();
      f.lg(len).i32c(4).geS().if_();
        f.lg(le).i32c(4).sub().ls(q);
        f.lg(h).lg(ls).ld32u().xor().i32c(M1).mul().ls(h);
        f.lg(h).lg(q).ld32u().xor().i32c(M1).mul().ls(h);
        f.lg(h).lg(h).i32c(16).shrU().xor().ls(h);
      f.else_();
        f.lg(ls).ls(q);
        f.loop('fnv').block('fnvD');
          f.lg(q).lg(le).geU().brIf('fnvD');
          f.lg(h).lg(q).ld8u().xor().i32c(FNV).mul().ls(h);
          f.lg(q).i32c(1).add().ls(q);
          f.br('fnv');
        f.end().end();
      f.end();
    f.end();

    f.lg(h).i32c(HT_MASK).and().ls(slot);
    f.gg(G_GEN).ls(gen);
    f.loop('probe');
      f.gg(G_HT).lg(slot).i32c(3).shl().add().ls(addr);
      f.lg(addr).ld32(4).ls(meta);
      f.lg(meta).i32c(16).shrU().lg(gen).ne().if_();
        f.gg(G_NXT).ls(nxt);
        f.lg(nxt).i32c(MAX_UNIQUE).geS().if_().i32c(-1).ret().end();
        f.lg(addr).lg(h).st32(0);
        f.lg(addr).lg(gen).i32c(16).shl().lg(nxt).or().st32(4);
        f.gg(G_ID_META).lg(nxt).i32c(3).shl().add().ls(mPtr);
        f.lg(mPtr).lg(ls).st32(0);
        f.lg(mPtr).lg(len).st16(4);
        f.lg(mPtr).lg(lineIdx).i32c(65535).lg(isOld).select().st16(6);
        f.lg(nxt).i32c(1).add().gs(G_NXT);
        f.lg(nxt).ret();
      f.end();
      f.lg(addr).ld32(0).lg(h).eq().if_();
        f.lg(meta).i32c(65535).and().ls(id);
        f.gg(G_ID_META).lg(id).i32c(3).shl().add().ls(mPtr);
        f.lg(mPtr).ld16u(4).lg(len).eq().if_();
          f.lg(mPtr).ld32(0).lg(ls).lg(len).call(F_EQ_BYTES).if_();
            f.lg(isOld).if_();
              f.lg(mPtr).i32c(65535).st16(6);
            f.end();
            f.lg(id).ret();
          f.end();
        f.end();
      f.end();
      f.lg(slot).i32c(1).add().i32c(HT_MASK).and().ls(slot);
      f.br('probe');
    f.end();
    f.i32c(-1);
    funcs.push(f);
  }

  // 7: solveOne(pos, avail, caseIdx, scratchBase, outBase, outEnd) -> outLen or -1
  // Stores nextPos (right after '}') into i32[scratchBase + 0].
  {
    const f = new FnBuilder([T_I32, T_I32, T_I32, T_I32, T_I32, T_I32], [T_I32]);
    const pos = 0, avail = 1, caseIdx = 2, scratchBase = 3, outBase = 4, outEnd = 5;

    let sOff = 0;
    const alloc = (bytes) => { const o = sOff; sOff += bytes; return o; };
    alloc(64); // Header: +0 RES_NEXT_POS, +8 tmpSpan (8B)
    const O_HT = alloc(HT_SIZE * 8);
    const O_A_OFF = alloc(MAX_LINES * 4);
    const O_B_OFF = alloc(MAX_LINES * 4);
    const O_A_LEN = alloc(MAX_LINES * 2);
    const O_A_ID = alloc(MAX_LINES * 2);
    const O_B_LEN = alloc(MAX_LINES * 2);
    const O_B_ID = alloc(MAX_LINES * 2);

    const O_OVL = alloc(4 * MAX_LINES * 2);
    const O_ID_META = O_OVL;
    const O_AP = O_OVL;
    const O_BP = O_OVL + MAX_LINES * 2;
    const O_MAP_A = O_OVL + 2 * MAX_LINES * 2;
    const O_MAP_B = O_OVL + 3 * MAX_LINES * 2;

    const O_UPREF_A = alloc(MAX_LINES * 2);
    const O_UPREF_B = alloc(MAX_LINES * 2);
    const O_CNT_A = alloc(MAX_LINES * 2);
    const O_CNT_B = alloc(MAX_LINES * 2);
    const O_V = alloc(2 * MAX_D * 4);
    const O_TR_OFF = alloc(MAX_D * 4);
    const O_TR_K0 = alloc(MAX_D * 4);
    const O_TR_DATA = alloc(MAX_TRACE * 2);
    const O_SNAKES = alloc(MAX_SNAKES * 2);
    const O_CH_O = alloc(MAX_CH * 2);
    const O_CH_P = alloc(MAX_CH * 2);
    const O_CH_DELS = alloc(MAX_CH * 2);
    const O_CH_INS = alloc(MAX_CH * 2);

    const bAOff = f.local(), bBOff = f.local();
    const bALen = f.local(), bAId = f.local(), bBLen = f.local(), bBId = f.local();
    const bAp = f.local(), bBp = f.local(), bMapA = f.local(), bMapB = f.local();
    const bUPrefA = f.local(), bUPrefB = f.local(), bCntA = f.local(), bCntB = f.local();
    const bV = f.local(), bTrOff = f.local(), bTrK0 = f.local(), bTrData = f.local();
    const bSnakes = f.local(), bChO = f.local(), bChP = f.local(), bChDels = f.local(), bChIns = f.local();
    const tmpSpan = f.local();

    const pat92 = f.local(T_V128);
    const mMask = f.local(), chunkPtr = f.local();

    // JSON object state
    const ks = f.local(), ke = f.local(), kLen = f.local();
    const gotInp = f.local(), oldS = f.local(), oldE = f.local(), newS = f.local(), newE = f.local();
    const keyCnt = f.local(), gotOld = f.local(), gotNew = f.local();

    // Scan state
    const n = f.local(), m = f.local(), oldEndedNL = f.local(), newEndedNL = f.local();
    const ls = f.local(), p = f.local(), bs = f.local(), c2 = f.local(), le = f.local();
    const lnLen = f.local(), id = f.local(), hint = f.local(), syncLim = f.local(), hl = f.local(), ao = f.local();
    const oldSyncEnd = f.local(), rem = f.local(), mk = f.local(), mEnd = f.local(), matchEndA = f.local();
    const hitNL = f.local(), fo = f.local(), bsCnt = f.local(), kIdx = f.local();
    const sp1 = f.local(), sp2 = f.local(), sEnd = f.local(), sLim = f.local();

    // Myers & Emit state
    const pre = f.local(), suf = f.local(), na = f.local(), nb = f.local();
    const nap = f.local(), nbp = f.local(), uCntA = f.local(), uCntB = f.local();
    const nCh = f.local(), deleted = f.local(), inserted = f.local();
    const vOffPtr = f.local(), delta = f.local(), d = f.local(), foundD = f.local();
    const activeLo = f.local(), activeHi = f.local(), kMin = f.local(), kMax = f.local();
    const newLo = f.local(), newHi = f.local(), liveLo = f.local(), liveHi = f.local();
    const k = f.local(), r = f.local(), av = f.local(), byD = f.local(), byI = f.local();
    const nx = f.local(), ny = f.local(), sx = f.local(), tPtr = f.local();
    const uVal = f.local(), bestU = f.local(), bestK = f.local(), bestX0 = f.local(), bestX1 = f.local();
    const y0 = f.local(), y1 = f.local(), uA1 = f.local(), uB1 = f.local();
    const mx = f.local(), my = f.local(), ua = f.local(), ub = f.local();
    const pOff = f.local(), pK0 = f.local(), pLen = f.local();
    const idxR = f.local(), idxA = f.local(), isDel = f.local(), startX = f.local(), sLen = f.local();
    const curK = f.local(), curX = f.local(), sPtr = f.local();
    const curO = f.local(), curP = f.local(), ox = f.local(), oy = f.local(), si = f.local(), sl = f.local(), ti = f.local();

    const nHunks = f.local(), hs = f.local(), he = f.local(), oldStart = f.local(), newStart = f.local();
    const after = f.local(), oldEnd = f.local(), at = f.local();
    const co = f.local(), cp = f.local(), dels = f.local(), ins = f.local();
    const outP = f.local(), srcP = f.local(), srcL = f.local(), copyLim = f.local(), copyEnd = f.local();

    const get32 = (baseLoc, idxPush) => { f.lg(baseLoc); idxPush(); return f.i32c(2).shl().add().ld32(0); };
    const set32 = (baseLoc, idxPush, valPush) => { f.lg(baseLoc); idxPush(); f.i32c(2).shl().add(); valPush(); f.st32(0); };
    const get16 = (baseLoc, idxPush) => { f.lg(baseLoc); idxPush(); return f.i32c(1).shl().add().ld16u(0); };
    const set16 = (baseLoc, idxPush, valPush) => { f.lg(baseLoc); idxPush(); f.i32c(1).shl().add(); valPush(); f.st16(0); };

    const inlineFindBs = (startLoc, endLoc, prefix) => {
      f.lg(startLoc).ls(sp1);
      f.i32c(-1).ls(bs);
      f.loop(`${prefix}Fb`).block(`${prefix}FbD`);
        f.lg(sp1).lg(endLoc).geU().brIf(`${prefix}FbD`);
        f.lg(sp1).vld().lg(pat92).i8eq().i8bitmask().lt(mMask).if_();
          f.lg(sp1).lg(mMask).ctz().add().ls(sp2);
          f.lg(sp2).lg(endLoc).ltU().if_().lg(sp2).ls(bs).end();
          f.br(`${prefix}FbD`);
        f.end();
        f.lg(sp1).i32c(16).add().ls(sp1);
        f.br(`${prefix}Fb`);
      f.end().end();
    };

    const ensureOut = (extraPush) => {
      f.gg(G_OUT_POS);
      extraPush();
      f.add().lg(outEnd).gtU().if_().i32c(-1).ret().end();
    };
    const writeByte = (b) => {
      f.gg(G_OUT_POS).lt(outP).i32c(b).st8(0);
      f.lg(outP).i32c(1).add().gs(G_OUT_POS);
    };
    const writeStr = (str) => {
      f.gg(G_OUT_POS).ls(outP);
      let off = 0;
      while (off + 4 <= str.length) {
        const w = (
          str.charCodeAt(off) |
          (str.charCodeAt(off + 1) << 8) |
          (str.charCodeAt(off + 2) << 16) |
          (str.charCodeAt(off + 3) << 24)
        ) | 0;
        f.lg(outP).i32c(w).st32u(off);
        off += 4;
      }
      while (off < str.length) {
        f.lg(outP).i32c(str.charCodeAt(off)).st8(off);
        off++;
      }
      f.lg(outP).i32c(str.length).add().gs(G_OUT_POS);
    };
    const writeHeader = (pushN, pushM, pushH, pushD, pushI) => {
      ensureOut(() => f.i32c(112));
      writeByte(34);
      writeStr('makefun-diff/1 old='); pushN(); f.call(F_WRITE_UINT);
      writeStr(' new='); pushM(); f.call(F_WRITE_UINT);
      writeStr(' hunks='); pushH(); f.call(F_WRITE_UINT);
      writeStr(' deleted='); pushD(); f.call(F_WRITE_UINT);
      writeStr(' inserted='); pushI(); f.call(F_WRITE_UINT);
      writeStr('\\n');
    };

    // Fast v128.store / i64.store / i32.store / u8 emit
    const writeLineRaw = (opByte, pushPtr, pushLen, pushBare, tag) => {
      pushPtr(); f.ls(srcP);
      pushLen(); f.ls(srcL);
      ensureOut(() => f.lg(srcL).i32c(8).add());
      f.gg(G_OUT_POS).ls(outP);
      f.lg(outP).i32c(opByte).st8(0);
      f.lg(outP).i32c(1).add().ls(outP);

      f.lg(srcP).lg(srcL).add().ls(copyEnd);
      f.lg(srcP).lg(srcL).i32c(-16).and().add().ls(copyLim);
      f.loop(`cV${tag}`).block(`cVD${tag}`);
        f.lg(srcP).lg(copyLim).geU().brIf(`cVD${tag}`);
        f.lg(outP).lg(srcP).vld().vst();
        f.lg(srcP).i32c(16).add().ls(srcP);
        f.lg(outP).i32c(16).add().ls(outP);
        f.br(`cV${tag}`);
      f.end().end();
      f.lg(srcP).i32c(8).add().lg(copyEnd).leU().if_();
        f.lg(outP).lg(srcP).ld64u().st64u();
        f.lg(srcP).i32c(8).add().ls(srcP);
        f.lg(outP).i32c(8).add().ls(outP);
      f.end();
      f.lg(srcP).i32c(4).add().lg(copyEnd).leU().if_();
        f.lg(outP).lg(srcP).ld32u().st32u();
        f.lg(srcP).i32c(4).add().ls(srcP);
        f.lg(outP).i32c(4).add().ls(outP);
      f.end();
      f.loop(`cB${tag}`).block(`cBD${tag}`);
        f.lg(srcP).lg(copyEnd).geU().brIf(`cBD${tag}`);
        f.lg(outP).lg(srcP).ld8u().st8(0);
        f.lg(srcP).i32c(1).add().ls(srcP);
        f.lg(outP).i32c(1).add().ls(outP);
        f.br(`cB${tag}`);
      f.end().end();

      pushBare();
      f.if_();
        f.lg(outP).i32c(0x5c | (0x6e << 8) | (0x25 << 16) | (0x5c << 24)).st32u(0);
        f.lg(outP).i32c(110).st8(4);
        f.lg(outP).i32c(5).add().ls(outP);
      f.end();
      f.lg(outP).gs(G_OUT_POS);
    };

    // Init
    f.i32c(92).i8splat().ls(pat92);
    f.lg(scratchBase).i32c(O_HT).add().gs(G_HT);
    f.lg(scratchBase).i32c(O_ID_META).add().gs(G_ID_META);
    f.lg(outBase).gs(G_OUT_POS);
    f.lg(outEnd).gs(G_OUT_END);
    f.lg(scratchBase).i32c(8).add().ls(tmpSpan);

    const setBase = (off, dst) => { f.lg(scratchBase).i32c(off).add().ls(dst); };
    setBase(O_A_OFF, bAOff); setBase(O_B_OFF, bBOff);
    setBase(O_A_LEN, bALen); setBase(O_A_ID, bAId); setBase(O_B_LEN, bBLen); setBase(O_B_ID, bBId);
    setBase(O_AP, bAp); setBase(O_BP, bBp); setBase(O_MAP_A, bMapA); setBase(O_MAP_B, bMapB);
    setBase(O_UPREF_A, bUPrefA); setBase(O_UPREF_B, bUPrefB); setBase(O_CNT_A, bCntA); setBase(O_CNT_B, bCntB);
    setBase(O_V, bV); setBase(O_TR_OFF, bTrOff); setBase(O_TR_K0, bTrK0); setBase(O_TR_DATA, bTrData);
    setBase(O_SNAKES, bSnakes);
    setBase(O_CH_O, bChO); setBase(O_CH_P, bChP); setBase(O_CH_DELS, bChDels); setBase(O_CH_INS, bChIns);
    f.lg(bV).i32c(MAX_D * 4).add().ls(vOffPtr);

    // Expect '{' at pos
    f.lg(pos).lg(avail).geU().if_().i32c(-1).ret().end();
    f.lg(pos).ld8u().i32c(123).ne().if_().i32c(-1).ret().end();
    f.lg(pos).i32c(1).add().lg(avail).call(F_SKIP_WS).ls(pos);
    f.i32c(0).ls(gotInp);

    f.loop('caseObj').block('caseObjDone');
      f.lg(pos).lg(avail).geU().if_().i32c(-1).ret().end();
      f.lg(pos).ld8u().i32c(125).eq().brIf('caseObjDone');
      f.lg(pos).lg(avail).lg(tmpSpan).call(F_SCAN_STR).ls(pos);
      f.lg(pos).i32c(0).ltS().if_().i32c(-1).ret().end();
      f.lg(tmpSpan).ld32(0).ls(ks);
      f.lg(tmpSpan).ld32(4).ls(ke);
      f.lg(ks).lg(ke).i32c(92).call(F_FIND_BYTE).i32c(0).geS().if_().i32c(-1).ret().end();
      f.lg(ke).lg(ks).sub().ls(kLen);
      f.lg(pos).lg(avail).call(F_SKIP_WS).ls(pos);
      f.lg(pos).lg(avail).geU().if_().i32c(-1).ret().end();
      f.lg(pos).ld8u().i32c(58).ne().if_().i32c(-1).ret().end();
      f.lg(pos).i32c(1).add().lg(avail).call(F_SKIP_WS).ls(pos);

      f.lg(kLen).i32c(5).eq()
        .lg(ks).ld32u(0).i32c(0x75706e69).eq().and()
        .lg(ks).ld8u(4).i32c(116).eq().and().if_();
        f.lg(pos).lg(avail).geU().if_().i32c(-1).ret().end();
        f.lg(pos).ld8u().i32c(123).ne().if_().i32c(-1).ret().end();
        f.lg(pos).i32c(1).add().lg(avail).call(F_SKIP_WS).ls(pos);
        f.i32c(0).lt(keyCnt).lt(gotOld).ls(gotNew);

        f.loop('inpObj').block('inpObjDone');
          f.lg(pos).lg(avail).geU().if_().i32c(-1).ret().end();
          f.lg(pos).ld8u().i32c(125).eq().brIf('inpObjDone');
          f.lg(pos).lg(avail).lg(tmpSpan).call(F_SCAN_STR).ls(pos);
          f.lg(pos).i32c(0).ltS().if_().i32c(-1).ret().end();
          f.lg(tmpSpan).ld32(0).ls(ks);
          f.lg(tmpSpan).ld32(4).ls(ke);
          f.lg(ks).lg(ke).i32c(92).call(F_FIND_BYTE).i32c(0).geS().if_().i32c(-1).ret().end();
          f.lg(ke).lg(ks).sub().i32c(3).ne().if_().i32c(-1).ret().end();
          f.lg(pos).lg(avail).call(F_SKIP_WS).ls(pos);
          f.lg(pos).lg(avail).geU().if_().i32c(-1).ret().end();
          f.lg(pos).ld8u().i32c(58).ne().if_().i32c(-1).ret().end();
          f.lg(pos).i32c(1).add().lg(avail).call(F_SKIP_WS).ls(pos);
          f.lg(pos).lg(avail).lg(tmpSpan).call(F_SCAN_STR).ls(pos);
          f.lg(pos).i32c(0).ltS().if_().i32c(-1).ret().end();

          f.lg(ks).ld8u(0).i32c(111).eq()
            .lg(ks).ld8u(1).i32c(108).eq().and()
            .lg(ks).ld8u(2).i32c(100).eq().and().if_();
            f.lg(tmpSpan).ld32(0).ls(oldS);
            f.lg(tmpSpan).ld32(4).ls(oldE);
            f.i32c(1).ls(gotOld);
          f.else_();
            f.lg(ks).ld8u(0).i32c(110).eq()
              .lg(ks).ld8u(1).i32c(101).eq().and()
              .lg(ks).ld8u(2).i32c(119).eq().and().if_();
              f.lg(tmpSpan).ld32(0).ls(newS);
              f.lg(tmpSpan).ld32(4).ls(newE);
              f.i32c(1).ls(gotNew);
            f.else_().i32c(-1).ret().end();
          f.end();
          f.lg(keyCnt).i32c(1).add().ls(keyCnt);
          f.lg(pos).lg(avail).call(F_SKIP_WS).ls(pos);
          f.lg(pos).lg(avail).geU().if_().i32c(-1).ret().end();
          f.lg(pos).ld8u().i32c(44).eq().if_();
            f.lg(pos).i32c(1).add().lg(avail).call(F_SKIP_WS).ls(pos);
            f.br('inpObj');
          f.end();
          f.lg(pos).ld8u().i32c(125).eq().brIf('inpObjDone');
          f.i32c(-1).ret();
        f.end().end();

        f.lg(keyCnt).i32c(2).ne().lg(gotOld).eqz().or().lg(gotNew).eqz().or().if_().i32c(-1).ret().end();
        f.lg(pos).i32c(1).add().ls(pos);
        f.i32c(1).ls(gotInp);
      f.else_();
        f.lg(pos).lg(avail).lg(tmpSpan).call(F_SKIP_VAL).ls(pos);
        f.lg(pos).i32c(0).ltS().if_().i32c(-1).ret().end();
      f.end();

      f.lg(pos).lg(avail).call(F_SKIP_WS).ls(pos);
      f.lg(pos).lg(avail).geU().if_().i32c(-1).ret().end();
      f.lg(pos).ld8u().i32c(44).eq().if_();
        f.lg(pos).i32c(1).add().lg(avail).call(F_SKIP_WS).ls(pos);
        f.br('caseObj');
      f.end();
      f.lg(pos).ld8u().i32c(125).eq().brIf('caseObjDone');
      f.i32c(-1).ret();
    f.end().end();

    f.lg(gotInp).eqz().if_().i32c(-1).ret().end();
    // Write nextPos = pos + 1 to RES_NEXT_POS
    f.lg(scratchBase).lg(pos).i32c(1).add().st32(RES_NEXT_POS);

    // Emit leading '[' or ','
    ensureOut(() => f.i32c(4));
    f.i32c(91).i32c(44).lg(caseIdx).eqz().select().ls(c2);
    f.gg(G_OUT_POS).lt(outP).lg(c2).st8(0);
    f.lg(outP).i32c(1).add().gs(G_OUT_POS);

    f.block('caseDone');

    // 1. Identical fast path
    f.lg(oldE).lg(oldS).sub().lt(lnLen);
    f.lg(newE).lg(newS).sub().eq().if_();
      f.lg(oldS).lg(newS).lg(lnLen).call(F_EQ_BYTES).if_();
        f.i32c(0).ls(n);
        f.lg(lnLen).i32c(0).gtS().if_();
          f.lg(oldS).ls(ls);
          f.loop('idScan').block('idScanDone');
            f.lg(ls).lg(oldE).geU().brIf('idScanDone');
            inlineFindBs(ls, oldE, 'id');
            f.lg(bs).i32c(0).ltS().brIf('idScanDone');
            f.lg(bs).i32c(1).add().lg(oldE).geU().if_().i32c(-1).ret().end();
            f.lg(bs).ld8u(1).ls(c2);
            f.lg(c2).i32c(117).eq().lg(c2).i32c(47).eq().or().if_().i32c(-1).ret().end();
            f.lg(c2).i32c(114).eq().if_();
              f.lg(bs).i32c(3).add().lg(oldE).ltU().if_();
                f.lg(bs).ld8u(2).i32c(92).eq().lg(bs).ld8u(3).i32c(110).eq().and().if_();
                  f.lg(n).i32c(1).add().ls(n);
                  f.lg(bs).i32c(4).add().ls(ls);
                  f.br('idScan');
                f.end();
              f.end();
            f.end();
            f.lg(c2).i32c(110).eq().if_().lg(n).i32c(1).add().ls(n).end();
            f.lg(bs).i32c(2).add().ls(ls);
            f.br('idScan');
          f.end().end();

          f.lg(lnLen).i32c(2).ltS()
            .lg(oldE).i32c(2).sub().ld8u(0).i32c(92).ne().or()
            .lg(oldE).i32c(1).sub().ld8u(0).i32c(110).ne().or().if_();
            f.lg(n).i32c(1).add().ls(n);
          f.else_();
            f.i32c(0).ls(bsCnt);
            f.lg(oldE).i32c(3).sub().ls(kIdx);
            f.loop('idBs').block('idBsDone');
              f.lg(kIdx).lg(oldS).ltS().brIf('idBsDone');
              f.lg(kIdx).ld8u(0).i32c(92).ne().brIf('idBsDone');
              f.lg(bsCnt).i32c(1).add().ls(bsCnt);
              f.lg(kIdx).i32c(1).sub().ls(kIdx);
              f.br('idBs');
            f.end().end();
            f.lg(bsCnt).i32c(1).and().if_().lg(n).i32c(1).add().ls(n).end();
          f.end();
        f.end();
        writeHeader(() => f.lg(n), () => f.lg(n), () => f.i32c(0), () => f.i32c(0), () => f.i32c(0));
        ensureOut(() => f.i32c(2));
        writeByte(34);
        f.br('caseDone');
      f.end();
    f.end();

    // Advance generation & reset nxt
    f.gg(G_GEN).i32c(1).add().ls(id);
    f.lg(id).i32c(32000).geS().if_();
      f.gg(G_HT).i32c(0).i32c(HT_SIZE * 8).memFill();
      f.i32c(1).ls(id);
    f.end();
    f.lg(id).gs(G_GEN);
    f.i32c(1).gs(G_NXT);

    // 2. scanOld with SIMD mask-drain carryover
    f.i32c(0).ls(n);
    f.lg(oldS).lt(ls).lt(p).ls(chunkPtr);
    f.i32c(1).ls(oldEndedNL);

    f.loop('oldChunks').block('oldChunksDone');
      f.lg(chunkPtr).lg(oldE).geU().brIf('oldChunksDone');
      f.lg(chunkPtr).vld().lg(pat92).i8eq().i8bitmask().ls(mMask);
      f.loop('oldDrain').block('oldDrainDone');
        f.lg(mMask).eqz().brIf('oldDrainDone');
        f.lg(chunkPtr).lg(mMask).ctz().add().ls(bs);
        f.lg(mMask).lg(mMask).i32c(1).sub().and().ls(mMask);
        f.lg(bs).lg(p).ltU().if_().br('oldDrain').end();
        f.lg(bs).lg(oldE).geU().if_().br('oldChunksDone').end();
        f.lg(bs).i32c(1).add().lg(oldE).geU().if_().i32c(-1).ret().end();
        f.lg(bs).ld8u(1).ls(c2);
        f.lg(c2).i32c(117).eq().lg(c2).i32c(47).eq().or().if_().i32c(-1).ret().end();
        f.i32c(0).ls(hitNL);
        f.lg(c2).i32c(110).eq().if_();
          f.lg(bs).i32c(2).add().ls(le);
          f.i32c(1).ls(hitNL);
        f.else_();
          f.lg(c2).i32c(114).eq().if_();
            f.lg(bs).i32c(3).add().lg(oldE).ltU().if_();
              f.lg(bs).ld8u(2).i32c(92).eq().lg(bs).ld8u(3).i32c(110).eq().and().if_();
                f.lg(bs).i32c(4).add().ls(le);
                f.i32c(1).ls(hitNL);
              f.end();
            f.end();
          f.end();
        f.end();
        f.lg(hitNL).eqz().if_();
          f.lg(bs).i32c(2).add().ls(p);
          f.lg(p).lg(chunkPtr).i32c(16).add().geU().brIf('oldDrainDone');
          f.br('oldDrain');
        f.end();

        f.lg(le).lg(ls).sub().ls(lnLen);
        f.lg(lnLen).i32c(65535).geU().lg(n).i32c(65530).geS().or().if_().i32c(-1).ret().end();
        f.lg(ls).lg(lnLen).i32c(1).lg(n).call(F_INTERN).ls(id);
        f.lg(id).i32c(0).ltS().if_().i32c(-1).ret().end();
        set32(bAOff, () => f.lg(n), () => f.lg(ls));
        set16(bALen, () => f.lg(n), () => f.lg(lnLen));
        set16(bAId, () => f.lg(n), () => f.lg(id));
        f.lg(n).i32c(1).add().ls(n);
        f.lg(le).lt(ls).ls(p);
        f.lg(p).lg(chunkPtr).i32c(16).add().geU().brIf('oldDrainDone');
        f.br('oldDrain');
      f.end().end();
      f.lg(chunkPtr).i32c(16).add().ls(chunkPtr);
      f.lg(p).lg(chunkPtr).gtU().if_().lg(p).ls(chunkPtr).end();
      f.br('oldChunks');
    f.end().end();

    f.lg(ls).lg(oldE).ltU().if_();
      f.i32c(0).ls(oldEndedNL);
      f.lg(oldE).lg(ls).sub().ls(lnLen);
      f.lg(lnLen).i32c(65535).geU().lg(n).i32c(65530).geS().or().if_().i32c(-1).ret().end();
      f.lg(ls).lg(lnLen).i32c(1).lg(n).call(F_INTERN).ls(id);
      f.lg(id).i32c(0).ltS().if_().i32c(-1).ret().end();
      set32(bAOff, () => f.lg(n), () => f.lg(ls));
      set16(bALen, () => f.lg(n), () => f.lg(lnLen));
      set16(bAId, () => f.lg(n), () => f.lg(id));
      f.lg(n).i32c(1).add().ls(n);
    f.end();

    // 3. scanNewSynced with 64-byte SIMD Block-Sync + CRLF shortcut
    f.i32c(0).lt(m).ls(hint);
    f.lg(newS).ls(ls);
    f.i32c(1).ls(newEndedNL);
    f.lg(n).lg(n).i32c(1).sub().i32c(0).lg(n).i32c(0).gtS().select()
      .lg(oldEndedNL).select().ls(syncLim);
    f.lg(syncLim).i32c(0).gtS().if_();
      get32(bAOff, () => f.lg(syncLim).i32c(1).sub());
      get16(bALen, () => f.lg(syncLim).i32c(1).sub());
      f.add().ls(oldSyncEnd);
    f.else_();
      f.lg(oldS).ls(oldSyncEnd);
    f.end();

    f.loop('newOuter').block('newOuterDone');
      f.lg(ls).lg(newE).geU().brIf('newOuterDone');

      f.lg(hint).lg(syncLim).ltS().if_();
        get32(bAOff, () => f.lg(hint)); f.ls(ao);
        f.lg(ao).ld8u().lg(ls).ld8u().eq().if_();
          // rem = min(oldSyncEnd - ao, newE - ls)
          f.lg(oldSyncEnd).lg(ao).sub().ls(rem);
          f.lg(newE).lg(ls).sub().ls(mEnd);
          f.lg(mEnd).lg(rem).ltS().if_().lg(mEnd).ls(rem).end();

          f.i32c(0).ls(mk);
          // 64B SIMD loop
          f.loop('blk64').block('blk64D');
            f.lg(mk).i32c(64).add().lg(rem).gtS().brIf('blk64D');
            f.lg(ao).lg(mk).add().ls(sp1);
            f.lg(ls).lg(mk).add().ls(sp2);
            f.lg(sp1).vld(0).lg(sp2).vld(0).i8eq()
              .lg(sp1).vld(16).lg(sp2).vld(16).i8eq().vand()
              .lg(sp1).vld(32).lg(sp2).vld(32).i8eq().vand()
              .lg(sp1).vld(48).lg(sp2).vld(48).i8eq().vand()
              .i8alltrue().eqz().brIf('blk64D');
            f.lg(mk).i32c(64).add().ls(mk);
            f.br('blk64');
          f.end().end();
          // 16B SIMD loop
          f.loop('blk16').block('blk16D');
            f.lg(mk).i32c(16).add().lg(rem).gtS().brIf('blk16D');
            f.lg(ao).lg(mk).add().vld(0).lg(ls).lg(mk).add().vld(0).i8eq().i8alltrue().eqz().brIf('blk16D');
            f.lg(mk).i32c(16).add().ls(mk);
            f.br('blk16');
          f.end().end();
          // 1B tail loop
          f.loop('blk1').block('blk1D');
            f.lg(mk).lg(rem).geS().brIf('blk1D');
            f.lg(ao).lg(mk).add().ld8u().lg(ls).lg(mk).add().ld8u().ne().brIf('blk1D');
            f.lg(mk).i32c(1).add().ls(mk);
            f.br('blk1');
          f.end().end();

          f.lg(ao).lg(mk).add().ls(matchEndA);
          // Emit all synced lines completely inside [ao .. matchEndA]
          f.loop('blast').block('blastD');
            f.lg(hint).lg(syncLim).geS().brIf('blastD');
            get16(bALen, () => f.lg(hint)); f.ls(hl);
            get32(bAOff, () => f.lg(hint)); f.lg(hl).add().lg(matchEndA).gtU().brIf('blastD');
            f.lg(m).i32c(65530).geS().if_().i32c(-1).ret().end();
            set32(bBOff, () => f.lg(m), () => f.lg(ls));
            set16(bBLen, () => f.lg(m), () => f.lg(hl));
            set16(bBId, () => f.lg(m), () => get16(bAId, () => f.lg(hint)));
            f.lg(m).i32c(1).add().ls(m);
            f.lg(ls).lg(hl).add().ls(ls);
            f.lg(hint).i32c(1).add().ls(hint);
            f.i32c(1).ls(newEndedNL);
            f.br('blast');
          f.end().end();
        f.end();
      f.end();

      f.lg(ls).lg(newE).geU().brIf('newOuterDone');

      // Scan one unmatched line in new
      f.lg(ls).ls(p);
      f.lg(newE).ls(le);
      f.i32c(0).ls(hitNL);
      f.loop('newLine').block('newLineDone');
        f.lg(p).lg(newE).geU().brIf('newLineDone');
        inlineFindBs(p, newE, 'ns');
        f.lg(bs).i32c(0).ltS().brIf('newLineDone');
        f.lg(bs).i32c(1).add().lg(newE).geU().if_().i32c(-1).ret().end();
        f.lg(bs).ld8u(1).ls(c2);
        f.lg(c2).i32c(117).eq().lg(c2).i32c(47).eq().or().if_().i32c(-1).ret().end();
        f.lg(c2).i32c(110).eq().if_();
          f.lg(bs).i32c(2).add().ls(le);
          f.i32c(1).ls(hitNL);
          f.br('newLineDone');
        f.end();
        f.lg(c2).i32c(114).eq().if_();
          f.lg(bs).i32c(3).add().lg(newE).ltU().if_();
            f.lg(bs).ld8u(2).i32c(92).eq().lg(bs).ld8u(3).i32c(110).eq().and().if_();
              f.lg(bs).i32c(4).add().ls(le);
              f.i32c(1).ls(hitNL);
              f.br('newLineDone');
            f.end();
          f.end();
        f.end();
        f.lg(bs).i32c(2).add().ls(p);
        f.br('newLine');
      f.end().end();

      f.lg(hitNL).ls(newEndedNL);
      f.lg(le).lg(ls).sub().ls(lnLen);
      f.lg(lnLen).i32c(65535).geU().lg(m).i32c(65530).geS().or().if_().i32c(-1).ret().end();
      f.lg(ls).lg(lnLen).i32c(0).i32c(65535).call(F_INTERN).ls(id);
      f.lg(id).i32c(0).ltS().if_().i32c(-1).ret().end();
      set32(bBOff, () => f.lg(m), () => f.lg(ls));
      set16(bBLen, () => f.lg(m), () => f.lg(lnLen));
      set16(bBId, () => f.lg(m), () => f.lg(id));
      f.lg(m).i32c(1).add().ls(m);
      f.lg(le).ls(ls);
      // Read firstOld at G_ID_META + id*8 + 6
      f.gg(G_ID_META).lg(id).i32c(3).shl().add().ld16u(6).ls(fo);
      f.lg(fo).i32c(65535).ne().if_().lg(fo).i32c(1).add().ls(hint).end();
      f.br('newOuter');
    f.end().end();

    // 4. Common prefix & suffix on aId / bId
    f.i32c(0).ls(pre);
    f.loop('preL').block('preD');
      f.lg(pre).lg(n).geS().lg(pre).lg(m).geS().or().brIf('preD');
      get16(bAId, () => f.lg(pre));
      get16(bBId, () => f.lg(pre));
      f.ne().brIf('preD');
      f.lg(pre).i32c(1).add().ls(pre);
      f.br('preL');
    f.end().end();

    f.i32c(0).ls(suf);
    f.lg(n).lg(pre).sub().ls(na);
    f.lg(m).lg(pre).sub().ls(nb);
    f.loop('sufL').block('sufD');
      f.lg(suf).lg(na).geS().lg(suf).lg(nb).geS().or().brIf('sufD');
      get16(bAId, () => f.lg(n).i32c(1).sub().lg(suf).sub());
      get16(bBId, () => f.lg(m).i32c(1).sub().lg(suf).sub());
      f.ne().brIf('sufD');
      f.lg(suf).i32c(1).add().ls(suf);
      f.br('sufL');
    f.end().end();

    f.lg(na).lg(suf).sub().ls(na);
    f.lg(nb).lg(suf).sub().ls(nb);
    f.i32c(0).lt(nCh).lt(deleted).ls(inserted);

    f.block('emitDone');
    f.block('afterChanges');

    f.lg(na).eqz().lg(nb).eqz().and().if_().br('afterChanges').end();
    f.lg(na).eqz().if_();
      set16(bChO, () => f.i32c(0), () => f.lg(pre));
      set16(bChP, () => f.i32c(0), () => f.lg(pre));
      set16(bChDels, () => f.i32c(0), () => f.i32c(0));
      set16(bChIns, () => f.i32c(0), () => f.lg(nb));
      f.i32c(1).ls(nCh);
      f.lg(nb).ls(inserted);
      f.br('afterChanges');
    f.end();
    f.lg(nb).eqz().if_();
      set16(bChO, () => f.i32c(0), () => f.lg(pre));
      set16(bChP, () => f.i32c(0), () => f.lg(pre));
      set16(bChDels, () => f.i32c(0), () => f.lg(na));
      set16(bChIns, () => f.i32c(0), () => f.i32c(0));
      f.i32c(1).ls(nCh);
      f.lg(na).ls(deleted);
      f.br('afterChanges');
    f.end();

    // 5. Count & strip (u16)
    f.lg(bCntA).i32c(0).gg(G_NXT).i32c(1).shl().memFill();
    f.lg(bCntB).i32c(0).gg(G_NXT).i32c(1).shl().memFill();

    f.i32c(0).ls(ti);
    f.loop('cntAL').block('cntAD');
      f.lg(ti).lg(na).geS().brIf('cntAD');
      get16(bAId, () => f.lg(pre).lg(ti).add()); f.ls(id);
      set16(bCntA, () => f.lg(id), () => get16(bCntA, () => f.lg(id)).i32c(1).add());
      f.lg(ti).i32c(1).add().ls(ti);
      f.br('cntAL');
    f.end().end();

    f.i32c(0).ls(ti);
    f.loop('cntBL').block('cntBD');
      f.lg(ti).lg(nb).geS().brIf('cntBD');
      get16(bBId, () => f.lg(pre).lg(ti).add()); f.ls(id);
      set16(bCntB, () => f.lg(id), () => get16(bCntB, () => f.lg(id)).i32c(1).add());
      f.lg(ti).i32c(1).add().ls(ti);
      f.br('cntBL');
    f.end().end();

    f.i32c(0).lt(nap).ls(uCntA);
    set16(bUPrefA, () => f.i32c(0), () => f.i32c(0));
    f.i32c(0).ls(ti);
    f.loop('strAL').block('strAD');
      f.lg(ti).lg(na).geS().brIf('strAD');
      get16(bAId, () => f.lg(pre).lg(ti).add()); f.ls(id);
      get16(bCntB, () => f.lg(id)).i32c(0).gtS().if_();
        set16(bMapA, () => f.lg(nap), () => f.lg(ti));
        set16(bAp, () => f.lg(nap), () => f.lg(id));
        get16(bCntA, () => f.lg(id)).i32c(1).eq();
        get16(bCntB, () => f.lg(id)).i32c(1).eq().and().if_();
          f.lg(uCntA).i32c(1).add().ls(uCntA);
        f.end();
        f.lg(nap).i32c(1).add().ls(nap);
        set16(bUPrefA, () => f.lg(nap), () => f.lg(uCntA));
      f.end();
      f.lg(ti).i32c(1).add().ls(ti);
      f.br('strAL');
    f.end().end();

    f.i32c(0).lt(nbp).ls(uCntB);
    set16(bUPrefB, () => f.i32c(0), () => f.i32c(0));
    f.i32c(0).ls(ti);
    f.loop('strBL').block('strBD');
      f.lg(ti).lg(nb).geS().brIf('strBD');
      get16(bBId, () => f.lg(pre).lg(ti).add()); f.ls(id);
      get16(bCntA, () => f.lg(id)).i32c(0).gtS().if_();
        set16(bMapB, () => f.lg(nbp), () => f.lg(ti));
        set16(bBp, () => f.lg(nbp), () => f.lg(id));
        get16(bCntA, () => f.lg(id)).i32c(1).eq();
        get16(bCntB, () => f.lg(id)).i32c(1).eq().and().if_();
          f.lg(uCntB).i32c(1).add().ls(uCntB);
        f.end();
        f.lg(nbp).i32c(1).add().ls(nbp);
        set16(bUPrefB, () => f.lg(nbp), () => f.lg(uCntB));
      f.end();
      f.lg(ti).i32c(1).add().ls(ti);
      f.br('strBL');
    f.end().end();

    f.lg(nap).eqz().lg(nbp).eqz().or().if_();
      set16(bChO, () => f.i32c(0), () => f.lg(pre));
      set16(bChP, () => f.i32c(0), () => f.lg(pre));
      set16(bChDels, () => f.i32c(0), () => f.lg(na));
      set16(bChIns, () => f.i32c(0), () => f.lg(nb));
      f.i32c(1).ls(nCh);
      f.lg(na).ls(deleted);
      f.lg(nb).ls(inserted);
      f.br('afterChanges');
    f.end();

    set16(bAp, () => f.lg(nap), () => f.i32c(65534));
    set16(bBp, () => f.lg(nbp), () => f.i32c(65535));

    // 6. Exact Snake-Dominance-Pruned Forward Myers
    f.lg(nap).lg(nbp).sub().ls(delta);
    f.i32c(0).ls(nx);
    f.loop('d0Sn').block('d0SnD');
      get16(bAp, () => f.lg(nx));
      get16(bBp, () => f.lg(nx));
      f.ne().brIf('d0SnD');
      f.lg(nx).i32c(1).add().ls(nx);
      f.br('d0Sn');
    f.end().end();

    set32(vOffPtr, () => f.i32c(0), () => f.lg(nx));
    set32(bTrOff, () => f.i32c(0), () => f.i32c(0));
    set32(bTrK0, () => f.i32c(0), () => f.i32c(0));
    set16(bTrData, () => f.i32c(0), () => f.lg(nx));
    f.i32c(1).ls(tPtr);
    f.i32c(-1).ls(foundD);
    f.lg(nx).lg(nap).geS().lg(nx).lg(nbp).geS().and().if_().i32c(0).ls(foundD).end();
    f.i32c(0).lt(activeLo).ls(activeHi);

    f.i32c(1).ls(d);
    f.loop('dLoop').block('dDone');
      f.lg(foundD).i32c(0).geS().brIf('dDone');
      f.lg(d).i32c(MAX_D - 4).geS().if_().i32c(-1).ret().end();

      f.lg(activeLo).i32c(1).sub().ls(kMin);
      f.lg(activeHi).i32c(1).add().ls(kMax);
      set32(vOffPtr, () => f.lg(kMin).i32c(1).sub(), () => f.i32c(NEG));
      set32(vOffPtr, () => f.lg(kMax).i32c(1).add(), () => f.i32c(NEG));

      f.lg(tPtr).lg(kMax).lg(kMin).sub().i32c(1).shrS().add().i32c(2).add().i32c(MAX_TRACE).gtS().if_().i32c(-1).ret().end();

      f.i32c(0).ls(bestU);
      f.i32c(1073741824).ls(newLo);
      f.i32c(-1073741824).ls(newHi);
      f.lg(kMin).ls(k);

      f.loop('kLoop').block('kDone');
        f.lg(k).lg(kMax).gtS().brIf('kDone');
        get32(vOffPtr, () => f.lg(k).i32c(1).sub()); f.ls(r);
        get32(vOffPtr, () => f.lg(k).i32c(1).add()); f.ls(av);
        f.lg(r).i32c(1).add().i32c(NEG)
          .lg(r).i32c(0).geS().lg(r).lg(nap).ltS().and().select().ls(byD);
        f.lg(av).i32c(NEG)
          .lg(av).i32c(0).geS().lg(av).lg(k).sub().lg(nbp).leS().and().select().ls(byI);
        f.lg(byD).lg(byI).lg(byD).lg(byI).geS().select().ls(nx);
        f.lg(nx).i32c(0).ltS().if_();
          set32(vOffPtr, () => f.lg(k), () => f.i32c(NEG));
        f.else_();
          f.lg(nx).ls(sx);
          f.lg(nx).lg(k).sub().ls(ny);
          f.loop('snL').block('snD');
            get16(bAp, () => f.lg(nx));
            get16(bBp, () => f.lg(ny));
            f.ne().brIf('snD');
            f.lg(nx).i32c(1).add().ls(nx);
            f.lg(ny).i32c(1).add().ls(ny);
            f.br('snL');
          f.end().end();
          set32(vOffPtr, () => f.lg(k), () => f.lg(nx));
          f.lg(k).lg(newLo).ltS().if_().lg(k).ls(newLo).end();
          f.lg(k).ls(newHi);

          get16(bUPrefA, () => f.lg(nx));
          get16(bUPrefA, () => f.lg(sx));
          f.sub().ls(uVal);
          f.lg(uVal).lg(bestU).gtS()
            .lg(uVal).lg(bestU).eq().lg(uVal).i32c(0).gtS().and().lg(nx).lg(bestX1).gtS().and().or().if_();
            f.lg(uVal).ls(bestU);
            f.lg(k).ls(bestK);
            f.lg(sx).ls(bestX0);
            f.lg(nx).ls(bestX1);
          f.end();

          f.lg(k).lg(delta).eq().lg(nx).lg(nap).geS().and().if_();
            f.lg(d).ls(foundD);
            set32(bTrOff, () => f.lg(d), () => f.lg(tPtr));
            f.br('dDone');
          f.end();
        f.end();
        f.lg(k).i32c(2).add().ls(k);
        f.br('kLoop');
      f.end().end();

      f.lg(bestU).i32c(0).gtS().if_();
        f.lg(bestX0).lg(bestK).sub().ls(y0);
        f.lg(bestX1).lg(bestK).sub().ls(y1);
        get16(bUPrefA, () => f.lg(bestX1)); f.ls(uA1);
        get16(bUPrefB, () => f.lg(y1)); f.ls(uB1);
        f.lg(newLo).ls(k);
        f.loop('prL').block('prD');
          f.lg(k).lg(newHi).gtS().brIf('prD');
          f.lg(k).lg(bestK).ne().if_();
            get32(vOffPtr, () => f.lg(k)); f.ls(nx);
            f.lg(nx).i32c(0).geS().lg(nx).lg(bestX1).leS().and().if_();
              f.lg(nx).lg(k).sub().ls(ny);
              f.lg(ny).lg(y1).leS().if_();
                f.lg(nx).lg(bestX0).lg(nx).lg(bestX0).gtS().select().ls(mx);
                f.lg(ny).lg(y0).lg(ny).lg(y0).gtS().select().ls(my);
                f.lg(uA1); get16(bUPrefA, () => f.lg(mx)); f.sub().ls(ua);
                f.lg(uB1); get16(bUPrefB, () => f.lg(my)); f.sub().ls(ub);
                f.lg(ub).i32c(1).shl().lg(k).lg(bestK).sub().gtS()
                  .lg(ua).i32c(1).shl().lg(bestK).lg(k).sub().gtS().and().if_();
                  set32(vOffPtr, () => f.lg(k), () => f.i32c(NEG));
                f.end();
              f.end();
            f.end();
          f.end();
          f.lg(k).i32c(2).add().ls(k);
          f.br('prL');
        f.end().end();
      f.end();

      f.i32c(1073741824).ls(liveLo);
      f.i32c(-1073741824).ls(liveHi);
      f.lg(newLo).ls(k);
      f.loop('loL').block('loD');
        f.lg(k).lg(newHi).gtS().brIf('loD');
        get32(vOffPtr, () => f.lg(k)); f.i32c(0).geS().if_();
          f.lg(k).ls(liveLo);
          f.br('loD');
        f.end();
        f.lg(k).i32c(2).add().ls(k);
        f.br('loL');
      f.end().end();

      f.lg(liveLo).lg(newHi).gtS().if_().i32c(-1).ret().end();

      f.lg(newHi).ls(k);
      f.loop('hiL').block('hiD');
        f.lg(k).lg(liveLo).ltS().brIf('hiD');
        get32(vOffPtr, () => f.lg(k)); f.i32c(0).geS().if_();
          f.lg(k).ls(liveHi);
          f.br('hiD');
        f.end();
        f.lg(k).i32c(2).sub().ls(k);
        f.br('hiL');
      f.end().end();

      set32(bTrOff, () => f.lg(d), () => f.lg(tPtr));
      set32(bTrK0, () => f.lg(d), () => f.lg(liveLo));
      f.lg(liveLo).ls(k);
      f.loop('svL').block('svD');
        f.lg(k).lg(liveHi).gtS().brIf('svD');
        get32(vOffPtr, () => f.lg(k)); f.ls(nx);
        set16(bTrData, () => f.lg(tPtr), () => f.i32c(65535).lg(nx).lg(nx).i32c(0).ltS().select());
        f.lg(tPtr).i32c(1).add().ls(tPtr);
        f.lg(k).i32c(2).add().ls(k);
        f.br('svL');
      f.end().end();

      f.lg(liveLo).ls(activeLo);
      f.lg(liveHi).ls(activeHi);
      f.lg(d).i32c(1).add().ls(d);
      f.br('dLoop');
    f.end().end();

    f.lg(foundD).i32c(0).ltS().if_().i32c(-1).ret().end();

    // Backtrack reading u16 traceData (65535 -> NEG)
    f.i32c(0).ls(sPtr);
    f.lg(delta).ls(curK);
    f.lg(nap).ls(curX);
    f.lg(foundD).ls(d);
    f.loop('btL').block('btD');
      f.lg(d).i32c(1).ltS().brIf('btD');
      get32(bTrOff, () => f.lg(d).i32c(1).sub()); f.ls(pOff);
      get32(bTrK0, () => f.lg(d).i32c(1).sub()); f.ls(pK0);
      get32(bTrOff, () => f.lg(d)); f.lg(pOff).sub().ls(pLen);

      f.lg(curK).i32c(1).sub().lg(pK0).sub().i32c(1).shrS().ls(idxR);
      f.lg(curK).i32c(1).add().lg(pK0).sub().i32c(1).shrS().ls(idxA);

      f.lg(idxR).i32c(0).geS().lg(idxR).lg(pLen).ltS().and().if_();
        get16(bTrData, () => f.lg(pOff).lg(idxR).add()); f.ls(r);
        f.i32c(NEG).lg(r).lg(r).i32c(65535).eq().select().ls(r);
      f.else_().i32c(NEG).ls(r).end();

      f.lg(idxA).i32c(0).geS().lg(idxA).lg(pLen).ltS().and().if_();
        get16(bTrData, () => f.lg(pOff).lg(idxA).add()); f.ls(av);
        f.i32c(NEG).lg(av).lg(av).i32c(65535).eq().select().ls(av);
      f.else_().i32c(NEG).ls(av).end();

      f.lg(r).i32c(1).add().i32c(NEG)
        .lg(r).i32c(0).geS().lg(r).lg(nap).ltS().and().select().ls(byD);
      f.lg(av).i32c(NEG)
        .lg(av).i32c(0).geS().lg(av).lg(curK).sub().lg(nbp).leS().and().select().ls(byI);

      f.lg(byD).lg(byI).geS().ls(isDel);
      f.lg(byD).lg(byI).lg(isDel).select().ls(startX);
      f.lg(curX).lg(startX).sub().ls(sLen);
      f.lg(sLen).i32c(0).gtS().if_();
        f.lg(sPtr).i32c(3).add().i32c(MAX_SNAKES).gtS().if_().i32c(-1).ret().end();
        set16(bSnakes, () => f.lg(sPtr), () => f.lg(startX));
        set16(bSnakes, () => f.lg(sPtr).i32c(1).add(), () => f.lg(startX).lg(curK).sub());
        set16(bSnakes, () => f.lg(sPtr).i32c(2).add(), () => f.lg(sLen));
        f.lg(sPtr).i32c(3).add().ls(sPtr);
      f.end();
      f.lg(isDel).if_();
        f.lg(r).ls(curX);
        f.lg(curK).i32c(1).sub().ls(curK);
      f.else_();
        f.lg(av).ls(curX);
        f.lg(curK).i32c(1).add().ls(curK);
      f.end();
      f.lg(d).i32c(1).sub().ls(d);
      f.br('btL');
    f.end().end();

    f.lg(curX).i32c(0).gtS().if_();
      f.lg(sPtr).i32c(3).add().i32c(MAX_SNAKES).gtS().if_().i32c(-1).ret().end();
      set16(bSnakes, () => f.lg(sPtr), () => f.i32c(0));
      set16(bSnakes, () => f.lg(sPtr).i32c(1).add(), () => f.i32c(0));
      set16(bSnakes, () => f.lg(sPtr).i32c(2).add(), () => f.lg(curX));
      f.lg(sPtr).i32c(3).add().ls(sPtr);
    f.end();

    // Expand snakes -> ch (u16)
    f.i32c(0).lt(curO).ls(curP);
    f.lg(sPtr).i32c(3).sub().ls(si);
    f.loop('expL').block('expD');
      f.lg(si).i32c(0).ltS().brIf('expD');
      get16(bSnakes, () => f.lg(si)); f.ls(sx);
      get16(bSnakes, () => f.lg(si).i32c(1).add()); f.ls(y0);
      get16(bSnakes, () => f.lg(si).i32c(2).add()); f.ls(sl);
      f.i32c(0).ls(ti);
      f.loop('expInL').block('expInD');
        f.lg(ti).lg(sl).geS().brIf('expInD');
        get16(bMapA, () => f.lg(sx).lg(ti).add()); f.ls(ox);
        get16(bMapB, () => f.lg(y0).lg(ti).add()); f.ls(oy);
        f.lg(ox).lg(curO).gtS().lg(oy).lg(curP).gtS().or().if_();
          f.lg(nCh).i32c(MAX_CH - 2).geS().if_().i32c(-1).ret().end();
          f.lg(ox).lg(curO).sub().ls(dels);
          f.lg(oy).lg(curP).sub().ls(ins);
          set16(bChO, () => f.lg(nCh), () => f.lg(pre).lg(curO).add());
          set16(bChP, () => f.lg(nCh), () => f.lg(pre).lg(curP).add());
          set16(bChDels, () => f.lg(nCh), () => f.lg(dels));
          set16(bChIns, () => f.lg(nCh), () => f.lg(ins));
          f.lg(nCh).i32c(1).add().ls(nCh);
          f.lg(deleted).lg(dels).add().ls(deleted);
          f.lg(inserted).lg(ins).add().ls(inserted);
        f.end();
        f.lg(ox).i32c(1).add().ls(curO);
        f.lg(oy).i32c(1).add().ls(curP);
        f.lg(ti).i32c(1).add().ls(ti);
        f.br('expInL');
      f.end().end();
      f.lg(si).i32c(3).sub().ls(si);
      f.br('expL');
    f.end().end();

    f.lg(na).lg(curO).gtS().lg(nb).lg(curP).gtS().or().if_();
      f.lg(nCh).i32c(MAX_CH - 2).geS().if_().i32c(-1).ret().end();
      f.lg(na).lg(curO).sub().ls(dels);
      f.lg(nb).lg(curP).sub().ls(ins);
      set16(bChO, () => f.lg(nCh), () => f.lg(pre).lg(curO).add());
      set16(bChP, () => f.lg(nCh), () => f.lg(pre).lg(curP).add());
      set16(bChDels, () => f.lg(nCh), () => f.lg(dels));
      set16(bChIns, () => f.lg(nCh), () => f.lg(ins));
      f.lg(nCh).i32c(1).add().ls(nCh);
      f.lg(deleted).lg(dels).add().ls(deleted);
      f.lg(inserted).lg(ins).add().ls(inserted);
    f.end();

    f.end(); // $afterChanges

    // 7. Count hunks and emit single JSON patch string
    f.i32c(0).lt(nHunks).ls(ti);
    f.loop('hCntL').block('hCntD');
      f.lg(ti).lg(nCh).geS().brIf('hCntD');
      f.lg(ti).eqz().if_();
        f.lg(nHunks).i32c(1).add().ls(nHunks);
      f.else_();
        get16(bChO, () => f.lg(ti));
        get16(bChO, () => f.lg(ti).i32c(1).sub());
        get16(bChDels, () => f.lg(ti).i32c(1).sub());
        f.add().sub().i32c(2 * CONTEXT).gtS().if_();
          f.lg(nHunks).i32c(1).add().ls(nHunks);
        f.end();
      f.end();
      f.lg(ti).i32c(1).add().ls(ti);
      f.br('hCntL');
    f.end().end();

    writeHeader(() => f.lg(n), () => f.lg(m), () => f.lg(nHunks), () => f.lg(deleted), () => f.lg(inserted));

    f.i32c(0).ls(hs);
    f.loop('hL').block('hD');
      f.lg(hs).lg(nCh).geS().brIf('hD');
      f.lg(hs).ls(he);
      f.loop('heL').block('heD');
        f.lg(he).i32c(1).add().lg(nCh).geS().brIf('heD');
        get16(bChO, () => f.lg(he).i32c(1).add());
        get16(bChO, () => f.lg(he));
        get16(bChDels, () => f.lg(he));
        f.add().sub().i32c(2 * CONTEXT).gtS().brIf('heD');
        f.lg(he).i32c(1).add().ls(he);
        f.br('heL');
      f.end().end();

      get16(bChO, () => f.lg(hs)); f.i32c(CONTEXT).sub().ls(oldStart);
      f.lg(oldStart).i32c(0).ltS().if_().i32c(0).ls(oldStart).end();
      get16(bChP, () => f.lg(hs));
      get16(bChO, () => f.lg(hs)); f.lg(oldStart).sub().sub().ls(newStart);

      f.lg(n);
      get16(bChO, () => f.lg(he));
      get16(bChDels, () => f.lg(he));
      f.add().sub().ls(after);
      f.lg(after).i32c(CONTEXT).lg(after).i32c(CONTEXT).ltS().select().ls(after);

      get16(bChO, () => f.lg(he));
      get16(bChDels, () => f.lg(he));
      f.add().lg(after).add().ls(oldEnd);

      get16(bChP, () => f.lg(he));
      get16(bChIns, () => f.lg(he));
      f.add().lg(after).add().ls(oy);

      ensureOut(() => f.i32c(64));
      writeStr('@ ');
      f.lg(oldStart).i32c(1).add().call(F_WRITE_UINT);
      writeByte(32);
      f.lg(oldEnd).lg(oldStart).sub().call(F_WRITE_UINT);
      writeByte(32);
      f.lg(newStart).i32c(1).add().call(F_WRITE_UINT);
      writeByte(32);
      f.lg(oy).lg(newStart).sub().call(F_WRITE_UINT);
      writeStr('\\n');

      f.lg(oldStart).ls(at);
      f.lg(hs).ls(ti);
      f.loop('ciL').block('ciD');
        f.lg(ti).lg(he).gtS().brIf('ciD');
        get16(bChO, () => f.lg(ti)); f.ls(co);
        get16(bChP, () => f.lg(ti)); f.ls(cp);
        get16(bChDels, () => f.lg(ti)); f.ls(dels);
        get16(bChIns, () => f.lg(ti)); f.ls(ins);

        f.loop('eq1L').block('eq1D');
          f.lg(at).lg(co).geS().brIf('eq1D');
          writeLineRaw(
            61,
            () => get32(bAOff, () => f.lg(at)),
            () => get16(bALen, () => f.lg(at)),
            () => f.lg(at).lg(n).i32c(1).sub().eq().lg(oldEndedNL).eqz().and(),
            '1'
          );
          f.lg(at).i32c(1).add().ls(at);
          f.br('eq1L');
        f.end().end();

        f.i32c(0).ls(ox);
        f.loop('delL').block('delD');
          f.lg(ox).lg(dels).geS().brIf('delD');
          f.lg(co).lg(ox).add().ls(kIdx);
          writeLineRaw(
            45,
            () => get32(bAOff, () => f.lg(kIdx)),
            () => get16(bALen, () => f.lg(kIdx)),
            () => f.lg(kIdx).lg(n).i32c(1).sub().eq().lg(oldEndedNL).eqz().and(),
            '2'
          );
          f.lg(ox).i32c(1).add().ls(ox);
          f.br('delL');
        f.end().end();

        f.i32c(0).ls(ox);
        f.loop('insL').block('insD');
          f.lg(ox).lg(ins).geS().brIf('insD');
          f.lg(cp).lg(ox).add().ls(kIdx);
          writeLineRaw(
            43,
            () => get32(bBOff, () => f.lg(kIdx)),
            () => get16(bBLen, () => f.lg(kIdx)),
            () => f.lg(kIdx).lg(m).i32c(1).sub().eq().lg(newEndedNL).eqz().and(),
            '3'
          );
          f.lg(ox).i32c(1).add().ls(ox);
          f.br('insL');
        f.end().end();

        f.lg(co).lg(dels).add().ls(at);
        f.lg(ti).i32c(1).add().ls(ti);
        f.br('ciL');
      f.end().end();

      f.loop('eq2L').block('eq2D');
        f.lg(at).lg(oldEnd).geS().brIf('eq2D');
        writeLineRaw(
          61,
          () => get32(bAOff, () => f.lg(at)),
          () => get16(bALen, () => f.lg(at)),
          () => f.lg(at).lg(n).i32c(1).sub().eq().lg(oldEndedNL).eqz().and(),
          '4'
        );
        f.lg(at).i32c(1).add().ls(at);
        f.br('eq2L');
      f.end().end();

      f.lg(he).i32c(1).add().ls(hs);
      f.br('hL');
    f.end().end();

    ensureOut(() => f.i32c(2));
    writeByte(34);

    f.end(); // $emitDone
    f.end(); // $caseDone
    f.gg(G_OUT_POS).lg(outBase).sub();
    funcs.push(f);
  }

  const typeSigs = [];
  const fnTypeIdx = [];
  for (const fn of funcs) {
    const sig = [...fn.params, 0xff, ...fn.results].join(',');
    let tIdx = typeSigs.findIndex((s) => s.key === sig);
    if (tIdx < 0) {
      tIdx = typeSigs.length;
      typeSigs.push({ key: sig, params: fn.params, results: fn.results });
    }
    fnTypeIdx.push(tIdx);
  }

  const typeSecBody = [...uleb(typeSigs.length)];
  for (const s of typeSigs) {
    typeSecBody.push(0x60, ...uleb(s.params.length), ...s.params, ...uleb(s.results.length), ...s.results);
  }

  const importSecBody = [1, ...strBytes('env'), ...strBytes('mem'), 0x02, 0x00, 0x01];
  const funcSecBody = [...uleb(funcs.length), ...fnTypeIdx.flatMap((i) => uleb(i))];

  const globalSecBody = [...uleb(NUM_GLOBALS)];
  for (let i = 0; i < NUM_GLOBALS; i++) globalSecBody.push(T_I32, 0x01, 0x41, 0x00, 0x0b);

  const exportSecBody = [1, ...strBytes('solveOne'), 0x00, ...uleb(F_SOLVE_ONE)];
  const codeSecBody = [...uleb(funcs.length)];
  for (const fn of funcs) {
    const body = fn.encodeBody();
    codeSecBody.push(...uleb(body.length), ...body);
  }

  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...sec(1, typeSecBody),
    ...sec(2, importSecBody),
    ...sec(3, funcSecBody),
    ...sec(6, globalSecBody),
    ...sec(7, exportSecBody),
    ...sec(10, codeSecBody),
  ]);
}
