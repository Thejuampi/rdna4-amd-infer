/* Native gfx1201 text path. Wave32 decode and tiled WMMA prefill. Keep the original
 * GGUF blocks in VRAM and use the engine's shared IQ integer dot products. */
#include "../core/ie_core.h"
#define G __attribute__((address_space(1)))
#define K __attribute__((amdgpu_kernel, visibility("protected"))) void
typedef unsigned char byte;
typedef unsigned short us;
typedef _Float16 half;
#define IE_RQP const G byte
#define IE_RQF const G float
#define IE_RQU const G unsigned
#include "ie_iqraw.inc"
#define X __builtin_amdgcn_workgroup_id_x()
#define Y __builtin_amdgcn_workgroup_id_y()
#define Z __builtin_amdgcn_workgroup_id_z()
#define L __builtin_amdgcn_workitem_id_x()
#define W (X * 8 + L / 32)
#define I (L % 32)
#define F G float *
#define B G byte *
#define U G unsigned *
#define LDS __attribute__((address_space(3), loader_uninitialized))
#define SYNC()                                                                                                         \
  do {                                                                                                                 \
    __asm__ volatile("s_wait_dscnt 0" ::: "memory");                                                                   \
    __builtin_amdgcn_s_barrier();                                                                                      \
    __asm__ volatile("s_wait_dscnt 0" ::: "memory");                                                                   \
  } while (0)
static inline float sh(float a, unsigned i) {
  union {
    float f;
    unsigned u;
  } v = {a};
  v.u = __builtin_amdgcn_ds_bpermute(i * 4, v.u);
  return v.f;
}
/* Same gfx12 row exchanges as ie_kernels.c, in the original reduction order. */
static inline float xor4(float a, unsigned m) {
  union {
    float f;
    int i;
  } v = {a};
  switch (m) {
  case 16:
    v.i = __builtin_amdgcn_permlanex16(v.i, v.i, 0x76543210, 0xfedcba98, 0, 0);
    break;
  case 8:
    v.i = __builtin_amdgcn_update_dpp(0, v.i, 0x168, 15, 15, 1);
    break;
  case 4:
    v.i = __builtin_amdgcn_update_dpp(0, v.i, 0x164, 15, 15, 1);
    break;
  case 2:
    v.i = __builtin_amdgcn_update_dpp(0, v.i, 0x162, 15, 15, 1);
    break;
  default:
    v.i = __builtin_amdgcn_update_dpp(0, v.i, 0x161, 15, 15, 1);
    break;
  }
  return v.f;
}
static inline float sum(float a) {
  for (int j = 16; j; j /= 2)
    a += xor4(a, j);
  return a;
}
static inline float mx(float a) {
  for (int j = 16; j; j /= 2)
    a = __builtin_fmaxf(a, xor4(a, j));
  return a;
}
static inline float ex(float a) { return __builtin_amdgcn_exp2f(a * 1.44269504089f); }
static inline float sig(float a) { return 1 / (1 + ex(-a)); }
static inline float sil(float a) { return a * sig(a); }
static inline float rs(float a) { return __builtin_amdgcn_rsqf(a + 1e-6f); }
static inline float hf(B p) { return *(G half *)p; }
static inline float bf(B p) {
  union {
    unsigned u;
    float f;
  } v = {((unsigned)*(G us *)p) << 16};
  return v.f;
}
static const signed char nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static inline float weight(B p, unsigned t, unsigned j) {
  if (t == 0)
    return ((F)p)[j];
  if (t == 30)
    return bf(p + j * 2);
  if (t == 8) {
    p += 34 * (j / 32);
    return hf(p) * ((G signed char *)p)[2 + j % 32];
  }
  unsigned i = j % 256, g = i / 32, l = i % 32;
  if (t == 23) {
    p += 136 * (j / 256);
    int s = ((p[4 + g / 2] >> (4 * (g % 2))) & 15) | (((*(G us *)(p + 2) >> (2 * g)) & 3) << 4);
    return hf(p) * (s - 32) * nl[(p[8 + 16 * g + l % 16] >> (4 * (l / 16))) & 15];
  }
  if (t == 14) {
    p += 210 * (j / 256);
    unsigned h = i / 128, b = (i % 128) / 32;
    int q = ((p[h * 64 + (b % 2) * 32 + l] >> (4 * (b / 2))) & 15) | (((p[128 + h * 32 + l] >> (2 * b)) & 3) << 4);
    return hf(p + 208) * ((G signed char *)p)[192 + i / 16] * (q - 32);
  }
  p += (t == 13 ? 176 : 144) * (j / 256);
  B s = p + 4;
  int a = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
  int b = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
  int q = (p[(t == 13 ? 48 : 16) + 32 * (g / 2) + l] >> (4 * (g % 2))) & 15;
  if (t == 13)
    q |= ((p[16 + l] >> g) & 1) << 4;
  return hf(p) * a * q - hf(p + 2) * b;
}
K qpack(F x, B y, unsigned n) {
  if (W >= n / 32)
    return;
  float a = x[Y * n + W * 32 + I], d = mx(__builtin_fabsf(a)) / 127;
  int v = d > 0 ? (int)__builtin_rintf(a / d) : 0;
  y += Y * (n + n / 4);
  y[W * 32 + I] = (byte)v;
  float s = sum(v);
  if (!I) {
    ((F)(y + n))[W] = d;
    ((U)(y + n + n / 8))[W] = (unsigned)(int)s;
  }
}
K mm(B p, F x, B q, F y, U route, unsigned t, unsigned n, unsigned m, unsigned bytes, unsigned mode) {
  unsigned r = W;
  if (r >= m)
    return;
  unsigned e = mode ? route[Y * 8 + Z] : 0, ix = mode == 2 ? Y * 8 + Z : Y;
  p += ((unsigned long long)e * m + r) * bytes;
  x += ix * n;
  q += ix * (n + n / 4);
  float a = 0;
  if (t == 18 || t == 21 || t == 22) {
    for (unsigned j = I; j < n / 32; j += 32) {
      if (t == 18)
        a += ie_rq_sub_iq3xxs(p, j / 8 * 98, q, n / 32, j);
      if (t == 21)
        a += ie_rq_sub_iq3s(p, j / 8 * 110, q, n / 32, j);
      if (t == 22)
        a += ie_rq_sub_iq2s(p, j / 8 * 82, q, n / 32, j);
    }
  } else
    for (unsigned j = I; j < n; j += 32)
      a += weight(p, t, j) * x[j];
  a = sum(a);
  if (!I)
    y[((mode ? Y * 8 + Z : Y) * m) + r] = a;
}
K norm(F x, F w, F y, unsigned n, unsigned groups) {
  static LDS float partial[8];
  unsigned base = (Y * groups + X) * n;
  float v[8], a = 0;
  for (int j = 0; j < 8; j++) {
    v[j] = x[base + L + 256 * j];
    a += v[j] * v[j];
  }
  a = sum(a);
  if (!I)
    partial[L / 32] = a;
  SYNC();
  a = rs(sum(I < 8 ? partial[I] : 0.f) / 2048);
  for (int j = 0; j < 8; j++)
    y[base + L + 256 * j] = v[j] * w[X * n + L + 256 * j] * a;
}
K low(F x, F y, F inj, unsigned last) {
  unsigned j = L;
  x += Y * (last ? 256 : 260);
  y[256 * Y + j] = sil(.25f * x[j]);
  if (!last && j < 4)
    inj[Y * 4 + j] = 2 * sig(.25f * x[256 + j]);
}
K mix(F x, F w, F y) {
  unsigned j = X * 256 + L;
  x += 8192 * Y + j;
  w += 8192 * Y + j;
  float a = 0;
  for (int h = 0; h < 4; h++)
    a += x[h * 2048] * sig(w[h * 2048]);
  y[Y * 2048 + j] = .25f * a;
}
K inject(F x, F y, F g) {
  unsigned j = X * 256 + L;
  x[Y * 8192 + j] += y[Y * 2048 + j % 2048] * g[Y * 4 + j / 2048];
}
K pleg(F k, F q, F v, F y) {
  if (W >= 4)
    return;
  unsigned b = Y * 8192 + W * 2048;
  float a = 0;
  for (unsigned j = I; j < 2048; j += 32)
    a += q[b + j] * k[b + j];
  a = sum(a) * .022097086912f;
  a = sig(__builtin_copysignf(__builtin_sqrtf(__builtin_fmaxf(__builtin_fabsf(a), 1e-6f)), a));
  for (unsigned j = I; j < 2048; j += 32)
    y[b + j] = a * v[Y * 2048 + j];
}
/* A long chunk reads its own history directly from the input matrix.
 * Commit only the final ring after all readers have finished. For short
 * verification pairs keep the serial update, including the rollback slot. */
K conv_tail(F x, F hist, unsigned T, U position, unsigned ple) {
  unsigned j = X * 256 + L, ring = ple ? 10 : 4, t = T - ring + Y;
  hist[((*position + t) % ring) * 8192 + j] = x[t * (ple ? 8192 : 12288) + j];
}
K conv(F x, F hist, B w, F y, F residual, unsigned T, U position, unsigned ple) {
  unsigned pos = *position, j = X * 256 + L, d = ple ? 3 : 1, ring = 3 * d + 1, stride = ple ? 8192 : 12288;
  for (unsigned t = T >= 16 ? Y : 0; t < (T >= 16 ? Y + 1 : T); t++) {
    unsigned p = pos + t, i = t * 8192 + j;
    float a = 0;
#pragma unroll
    for (unsigned h = 0; h < 4; h++)
      if (p >= h * d) {
        float u = t >= h * d ? x[(t - h * d) * stride + j] : hist[((p - h * d) % ring) * 8192 + j];
        a += u * (ple ? (float)((G half *)w)[4 * j + 3 - h] : ((F)w)[4 * j + 3 - h]);
      }
    if (T < 16)
      hist[(p % ring) * 8192 + j] = x[t * stride + j];
    if (ple)
      residual[i] += y[i] + sil(a);
    else
      y[i] = sil(a);
  }
}

/* One wave prepares a head once. The 128 recurrent columns reuse
 * normalized keys, query scale, decay and beta without changing the
 * order of the recurrent floating point updates. */
K prepare_delta(F x, F ba, F A, F bias, F scale) {
  unsigned h = W;
  if (h < 16) {
    F p = x + Y * 8192 + h * 128 + I;
    float a = 0, b = 0, k[4];
    for (int z = 0; z < 4; z++) {
      float q = p[32 * z];
      k[z] = p[2048 + 32 * z];
      a += q * q;
      b += k[z] * k[z];
    }
    a = rs(sum(a)) * .0883883476483f;
    b = rs(sum(b));
    if (!I)
      scale[Y * 16 + h] = a;
    for (int z = 0; z < 4; z++)
      p[2048 + 32 * z] = k[z] * b;
  }
  if (!I) {
    float u = ba[Y * 64 + 32 + h] + bias[h];
    float sp = __builtin_fmaxf(u, 0) + __builtin_amdgcn_logf(1 + ex(-__builtin_fabsf(u))) * .69314718056f;
    ba[Y * 64 + 32 + h] = ex(A[h] * sp);
    ba[Y * 64 + h] = sig(ba[Y * 64 + h]);
  }
}
/* Four state columns reuse the same normalized key and query. Each
 * column retains the original wave reduction and update order. */
K delta(F x, F ba, F scale, F state, F out, unsigned T, F undo, unsigned verify) {
  unsigned row = 4 * W, h = row / 128;
  float st[4][4];
  for (int u = 0; u < 4; u++)
    for (int z = 0; z < 4; z++)
      st[u][z] = state[(row + u) * 128 + I + 32 * z];
#pragma unroll 2
  for (unsigned t = 0; t < T; t++) {
    F p = x + t * 8192 + h % 16 * 128 + I;
    float k[4], q[4], decay = ba[t * 64 + 32 + h], beta = ba[t * 64 + h], a = scale[t * 16 + h % 16];
    for (int z = 0; z < 4; z++) {
      q[z] = p[32 * z];
      k[z] = p[2048 + 32 * z];
    }
#pragma unroll
    for (unsigned u = 0; u < 4; u++) {
      float v = 0, y = 0;
      for (int z = 0; z < 4; z++) {
        st[u][z] *= decay;
        v += st[u][z] * k[z];
      }
      v = (x[t * 8192 + 4096 + row + u] - sum(v)) * beta;
      for (int z = 0; z < 4; z++) {
        st[u][z] += k[z] * v;
        y += st[u][z] * q[z];
      }
      if (!t && verify)
        for (int z = 0; z < 4; z++)
          undo[(row + u) * 128 + I + 32 * z] = st[u][z];
      y = sum(y);
      if (!I)
        out[t * 4096 + row + u] = a * y;
    }
  }
  for (int u = 0; u < 4; u++)
    for (int z = 0; z < 4; z++)
      state[(row + u) * 128 + I + 32 * z] = st[u][z];
}
K dgate(F x, F w, F z) {
  x += Y * 4096 + W * 128;
  z += Y * 12288 + 8192 + W * 128;
  float a = 0;
  for (int j = I; j < 128; j += 32)
    a += x[j] * x[j];
  a = rs(sum(a) / 128);
  for (int j = I; j < 128; j += 32)
    x[j] *= a * w[j] * sig(z[j]);
}
K router(F logits, F x, F gate, U ids, F probs, F sg) {
  // Each lane owns eight candidates. Match the scalar tie break by expert id.
  if (L < 32) {
    float v[8], weights[8], total = 0, first = 0;
    for (unsigned j = 0; j < 8; j++)
      v[j] = logits[Y * 256 + 32 * j + I];
    for (unsigned k = 0; k < 8; k++) {
      float best = -__builtin_inff();
      unsigned id = 256;
#pragma unroll
      for (unsigned j = 0; j < 8; j++)
        if (v[j] > best) {
          best = v[j];
          id = 32 * j + I;
        }
      float top = mx(best);
      unsigned chosen = (unsigned)(-mx(best == top ? -(float)id : -256.f));
      if (!I)
        ids[Y * 8 + k] = chosen;
#pragma unroll
      for (unsigned j = 0; j < 8; j++)
        if (32 * j + I == chosen)
          v[j] = -__builtin_inff();
      if (!k)
        first = top;
      weights[k] = ex(top - first);
      total += weights[k];
    }
    if (!I)
      for (unsigned k = 0; k < 8; k++)
        probs[Y * 8 + k] = weights[k] / total;
  } else if (L < 64) {
    float a = 0;
#pragma unroll 8
    for (int j = I; j < 2048; j += 32)
      a += x[Y * 2048 + j] * gate[j];
    a = sum(a);
    if (!I)
      sg[Y] = sig(a);
  }
}
K sw(F a, F b) {
  unsigned i = Y * 512 + X * 256 + L;
  a[i] = sil(a[i]) * b[i];
}
K combine(F shared, F routed, F sg, F probs) {
  unsigned j = X * 256 + L;
  float v = shared[Y * 2048 + j] * sg[Y];
  for (int z = 0; z < 8; z++)
    v += routed[(Y * 8 + z) * 2048 + j] * probs[Y * 8 + z];
  shared[Y * 2048 + j] = v;
}
/* Rotate the first 64 channels (text positions), then apply a normalized
 * orthogonal Walsh transform to each 32-channel group before KV packing. */
static inline float had(float x) {
  for (unsigned j = 1; j < 32; j *= 2) {
    float y = xor4(x, j);
    x = I & j ? y - x : x + y;
  }
  return x * .176776695296637f;
}
static inline void rope(float *v, unsigned pos, G float *freq) {
  float a = v[0], b = v[1], p = (float)pos * freq[I];
  float cycles = __builtin_rintf(p * .15915494309189535f);
  float r = __builtin_fmaf(-cycles, 6.283185307179586f, p) + cycles * 1.74845553e-7f;
  float c = __builtin_amdgcn_cosf(r * .15915494309189535f), s = __builtin_amdgcn_sinf(r * .15915494309189535f);
  v[0] = a * c - b * s;
  v[1] = b * c + a * s;
}
static inline void pack4(B p, float x) {
  float d = mx(__builtin_fabsf(x)) / 7;
  int v = d > 0 ? (int)__builtin_rintf(x / d) : 0;
  unsigned hi = (unsigned)(int)sh((float)v, I ^ 16) + 8;
  if (I < 16)
    p[2 + I] = (byte)((v + 8) | (hi << 4));
  if (!I)
    *(G half *)p = d;
}
static inline float get4(B p) { return hf(p) * ((int)((p[2 + I % 16] >> (I / 16 * 4)) & 15) - 8); }
K qkv(F q, F k, F v, F qw, F kw, F qr, B kv, B G *cold, unsigned hot, F freq, U position, unsigned warm) {
  unsigned pos = *position;
  if (W >= 18 || (warm && W < 16))
    return;
  unsigned isq = W < 16, h = isq ? W : W - 16, p = pos + Y;
  F x = isq ? q + Y * 8192 + h * 512 : k + Y * 512 + h * 256;
  F w = isq ? qw : kw;
  float a[8], s = 0;
  for (int j = 0; j < 8; j++) {
    a[j] = x[j * 32 + I];
    s += a[j] * a[j];
  }
  s = rs(sum(s) / 256);
  for (int j = 0; j < 8; j++)
    a[j] *= s * w[j * 32 + I];
  rope(a, p, freq);
  for (int j = 0; j < 8; j++) {
    float z = had(a[j]);
    if (isq)
      qr[Y * 4096 + h * 256 + j * 32 + I] = z;
    else {
      B dst = (p < hot ? kv + p * 576 : cold[(p - hot) / 4096] + ((p - hot) % 4096) * 576) + h * 144 + j * 18;
      pack4(dst, z);
      pack4(dst + 288, had(v[Y * 512 + h * 256 + j * 32 + I]));
    }
  }
}
K indexq(F q, F k, F qw, F kw, F freq, F raw, G half * G * pool, U position, unsigned warm) {
  unsigned pos = *position;
  unsigned p = pos + Y;
  if (W >= 5 || (warm && W < 4))
    return;
  if (W == 4 && p % 4 != 3)
    return;
  float a[4], s = 0;
  for (int j = 0; j < 4; j++) {
    unsigned i = 32 * j + I;
    float z = 0;
    if (W == 4) {
      for (int t = 0; t < 4; t++)
        z += (Y >= (unsigned)t ? k[(Y - t) * 128 + i] : raw[(p - t) % 4 * 128 + i]);
      z *= .25f;
    } else
      z = q[Y * 512 + 128 * W + i];
    a[j] = z;
    s += z * z;
  }
  s = rs(sum(s) / 128);
  for (int j = 0; j < 4; j++)
    a[j] *= s * (W == 4 ? kw : qw)[32 * j + I];
  rope(a, W == 4 ? p - 3 : p, freq);
  for (int j = 0; j < 4; j++)
    if (W == 4)
      pool[p / 16384][(p / 4 % 4096) * 128 + j * 32 + I] = a[j];
    else
      q[Y * 512 + 128 * W + j * 32 + I] = a[j];
}
K tailkey(F k, F raw, U position, unsigned T) {
  unsigned pos = *position;
  unsigned j = L % 128;
  if (L >= 128)
    return;
  for (unsigned t = T > 4 ? T - 4 : 0; t < T; t++)
    raw[((pos + t) % 4) * 128 + j] = k[t * 128 + j];
}
K scores(F q, G half * G * pool, U out, unsigned stride, U position, unsigned offset) {
  unsigned pos = *position + offset;
  if (W >= (pos + Y + 1) / 4 || pos + Y < 2048)
    return;
  float s = 0;
  for (int h = 0; h < 4; h++) {
    float a = 0;
    for (int j = I; j < 128; j += 32)
      a += q[Y * 512 + h * 128 + j] * (float)pool[W / 4096][(W % 4096) * 128 + j];
    s += __builtin_fmaxf(sum(a), 0);
  }
  union {
    float f;
    unsigned u;
  } v = {s};
  if (!I)
    out[Y * stride + W] = v.u;
}
/* A wave scores a 4-query by 4-key tile. Query and key operands are reused
 * within the tile, preserving each scalar FMA and the wave32 reduction tree. */
K scores_batch(F q, G half * G *pool, U out, unsigned stride, U position, unsigned offset, unsigned count) {
  unsigned first_q = 4 * Y, first_k = 32 * X + L / 32;
  unsigned pos = *position + offset, last_q = first_q + 3 < count ? first_q + 3 : count - 1;
  unsigned keys = (pos + last_q + 1) / 4;
  if (first_k >= keys || pos + last_q < 2048)
    return;
  float key[4][4], scores4[4][4] = {0};
#pragma unroll
  for (unsigned k = 0; k < 4; k++) {
    unsigned group = first_k + 8 * k;
    if (group >= keys)
      group = first_k;
    G half *row = pool[group / 4096] + (group % 4096) * 128 + I;
#pragma unroll
    for (unsigned j = 0; j < 4; j++)
      key[k][j] = (float)row[j * 32];
  }
#pragma unroll
  for (unsigned h = 0; h < 4; h++) {
#pragma unroll
    for (unsigned t = 0; t < 4; t++) {
      unsigned y = first_q + t <= last_q ? first_q + t : last_q;
      F row = q + y * 512 + h * 128 + I;
      float query[4];
#pragma unroll
      for (unsigned j = 0; j < 4; j++)
        query[j] = row[j * 32];
#pragma unroll
      for (unsigned k = 0; k < 4; k++) {
        float dot = 0;
#pragma unroll
        for (unsigned j = 0; j < 4; j++)
          dot += query[j] * key[k][j];
        scores4[t][k] += __builtin_fmaxf(sum(dot), 0);
      }
    }
  }
  if (!I) {
#pragma unroll
    for (unsigned t = 0; t < 4; t++) {
      unsigned y = first_q + t;
#pragma unroll
      for (unsigned k = 0; k < 4; k++) {
        unsigned g = first_k + 8 * k;
        if (y < count && pos + y >= 2048 && g < (pos + y + 1) / 4) {
          union { float f; unsigned u; } v = {scores4[t][k]};
          out[y * stride + g] = v.u;
        }
      }
    }
  }
}
/* Radix selection on nonnegative scores. Break equal scores by position. */
K select512(U scores, U ids, unsigned stride, U position, unsigned offset) {
  unsigned pos = *position + offset;
  unsigned n = (pos + Y + 1) / 4;
  if (n <= 512)
    return;
  scores += Y * stride;
  ids += Y * 512;
  static LDS unsigned hist[256], prefix, mask, need;
  if (!L) {
    prefix = mask = 0;
    need = 512;
  }
  SYNC();
  for (int b = 24; b >= 0; b -= 8) {
    hist[L] = 0;
    SYNC();
    unsigned m = mask, p = prefix;
    for (unsigned j = L; j < n; j += 256) {
      unsigned v = scores[j];
      if ((v & m) == p)
        __atomic_fetch_add(hist + ((v >> b) & 255), 1, 0);
    }
    SYNC();
    if (!L) {
      for (int i = 255; i >= 0; i--) {
        if (need <= hist[i]) {
          prefix |= (unsigned)i << b;
          break;
        }
        need -= hist[i];
      }
      mask |= 255u << b;
    }
    SYNC();
  }
  /* Each lane owns a contiguous interval. Scan the interval counts
   * twice to preserve position order for both winners and boundary ties.
   * This avoids a serial walk over up to 262144 pooled keys. */
  unsigned limit = prefix, lo = (n * L) / 256, hi = (n * (L + 1)) / 256;
  unsigned greater = 0, equal = 0;
  for (unsigned j = lo; j < hi; j++) {
    unsigned v = scores[j];
    greater += v > limit;
    equal += v == limit;
  }
  unsigned offsets[2];
  for (unsigned pass = 0; pass < 2; pass++) {
    unsigned own = pass ? equal : greater, v = own;
    for (unsigned d = 1; d < 32; d *= 2) {
      unsigned a = __builtin_amdgcn_ds_bpermute(((I - d) & 31) * 4, v);
      if (I >= d)
        v += a;
    }
    if (I == 31)
      hist[L / 32] = v;
    SYNC();
    unsigned before = v - own;
    for (unsigned w = 0; w < L / 32; w++)
      before += hist[w];
    offsets[pass] = before + (pass ? 512 - need : 0);
    SYNC();
  }
  for (unsigned j = lo; j < hi; j++) {
    unsigned v = scores[j];
    if (v > limit)
      ids[offsets[0]++] = j;
    else if (v == limit && offsets[1] < 512)
      ids[offsets[1]++] = j;
  }
}

/* Stage each selected cold group just once for all tokens and heads.
 * Map entries are local to this layer and chunk, so rollback and prefix
 * restoration cannot expose stale values. Excess groups use the page table. */
K reset_stage(U map, U list, unsigned stride, U position, unsigned T, unsigned hot) {
  if (*position + T <= hot)
    return;
  if (!X && !L)
    list[0] = 0;
  unsigned j = X * 256 + L;
  if (j < stride)
    map[j] = 0;
}
K mark_stage(U ids, U map, U list, U position, unsigned hot) {
  unsigned n = *position + Y + 1, full = n / 4;
  if (n <= hot)
    return;
  for (unsigned i = L; i < (full > 512 ? 512 : full) + (n % 4 != 0); i += 256) {
    unsigned g = i == (full > 512 ? 512 : full) ? full : (full > 512 ? ids[Y * 512 + i] : i);
    if (g < hot / 4)
      continue;
    unsigned old = __atomic_exchange_n(map + g, 1, 0);
    if (!old) {
      unsigned slot = __atomic_fetch_add(list, 1, 0);
      if (slot < 8192)
        list[1 + slot] = g;
    }
  }
}
K stage_kv(B G *cold, B stage, U map, U list, U position, unsigned T, unsigned hot) {
  if (*position + T <= hot || X >= list[0])
    return;
  unsigned g = list[1 + X], p = 4 * g - hot;
  if (!L)
    map[g] = X + 2;
  typedef unsigned u4 __attribute__((ext_vector_type(4)));
  if (L < 144)
    ((G u4 *)(stage + X * 2304))[L] = ((G u4 *)(cold[p / 4096] + (p % 4096) * 576))[L];
}
/* Four query heads share one unpack of each selected key and value. */
/* The reference rounds weight * value before contracting acc * old + term. */
static inline float rounded_weighted_value(float weight, float value) {
  float term = weight * value;
  __asm__("" : "+v"(term));
  return term;
}
static __attribute__((always_inline)) inline void attend_body(F q, B kv, B G *cold, unsigned hot, B stage, U map, U ids, F tmp, U position, unsigned offset, unsigned skip_unit) {
  unsigned pos = *position + offset;
  unsigned n = pos + Y + 1, full = n / 4, nn = full > 512 ? 2048 + n % 4 : n;
  unsigned h = 4 * Z, part = W;
  float a[4][8] = {0}, u[4][8], m[4] = {-1e30f, -1e30f, -1e30f, -1e30f}, s[4] = {0};
  for (unsigned g = 0; g < 4; g++)
    for (unsigned j = 0; j < 8; j++)
      u[g][j] = q[Y * 4096 + (h + g) * 256 + j * 32 + I];
  for (unsigned i = part; i < nn; i += 32) {
    unsigned p = full <= 512 ? i : (i < 2048 ? 4 * ids[Y * 512 + i / 4] + i % 4 : full * 4 + i - 2048);
    B k;
    if (p < hot)
      k = kv + p * 576;
    else {
      unsigned slot = map[p / 4];
      k = slot >= 2 ? stage + (slot - 2) * 2304 + (p % 4) * 576 : cold[(p - hot) / 4096] + ((p - hot) % 4096) * 576;
    }
    k += (h / 8) * 144;
    float key[8], val[8];
    for (unsigned j = 0; j < 8; j++) {
      key[j] = get4(k + 18 * j);
      val[j] = get4(k + 288 + 18 * j);
    }
    if (skip_unit) {
      float top[4], weight[4];
      unsigned stable = 1;
#pragma unroll
      for (unsigned g = 0; g < 4; g++) {
        float dot = 0;
        for (int j = 0; j < 8; j++)
          dot += key[j] * u[g][j];
        dot = sum(dot) * .0625f;
        top[g] = __builtin_fmaxf(m[g], dot);
        weight[g] = ex(dot - top[g]);
        stable &= top[g] == m[g];
      }
      /* Take one uniform decision for all four heads in this wave. */
      if (__builtin_amdgcn_ballot_w32(stable) == 0xffffffffu) {
#pragma unroll
        for (unsigned g = 0; g < 4; g++) {
          for (int j = 0; j < 8; j++)
            a[g][j] += rounded_weighted_value(weight[g], val[j]);
          s[g] += weight[g];
        }
      } else {
#pragma unroll
        for (unsigned g = 0; g < 4; g++) {
          float old = ex(m[g] - top[g]);
          for (int j = 0; j < 8; j++)
            a[g][j] = __builtin_fmaf(a[g][j], old, weight[g] * val[j]);
          s[g] = __builtin_fmaf(s[g], old, weight[g]);
        }
      }
      for (unsigned g = 0; g < 4; g++)
        m[g] = top[g];
    } else {
#pragma unroll
    for (unsigned g = 0; g < 4; g++) {
      float dot = 0;
      for (int j = 0; j < 8; j++)
        dot += key[j] * u[g][j];
      dot = sum(dot) * .0625f;
      float top = __builtin_fmaxf(m[g], dot), old = ex(m[g] - top), v = ex(dot - top);
      for (int j = 0; j < 8; j++)
        a[g][j] = a[g][j] * old + v * val[j];
      s[g] = s[g] * old + v;
      m[g] = top;
    }
    }
  }
#pragma unroll
  for (unsigned g = 0; g < 4; g++) {
    F dst = tmp + ((Y * 16 + h + g) * 32 + part) * 258;
    for (int j = 0; j < 8; j++)
      dst[j * 32 + I] = a[g][j];
    if (!I) {
      dst[256] = m[g];
      dst[257] = s[g];
    }
  }
}
K attend(F q, B kv, B G *cold, unsigned hot, B stage, U map, U ids, F tmp, U position, unsigned offset) {
  attend_body(q, kv, cold, hot, stage, map, ids, tmp, position, offset, 0);
}
K attend_stable(F q, B kv, B G *cold, unsigned hot, B stage, U map, U ids, F tmp, U position, unsigned offset) {
  attend_body(q, kv, cold, hot, stage, map, ids, tmp, position, offset, 1);
}
K finishatt(F tmp, F q, F y) {
  unsigned h = W / 8, j = W % 8;
  tmp += (Y * 16 + h) * 32 * 258;
  float m = mx(tmp[I * 258 + 256]), s = 0, v = 0;
  float factor = ex(tmp[I * 258 + 256] - m), part = tmp[I * 258 + 257];
#pragma unroll 8
  for (int p = 0; p < 32; p++) {
    float a = sh(factor, p);
    s += a * sh(part, p);
    v += a * tmp[p * 258 + j * 32 + I];
  }
  y[Y * 4096 + h * 256 + j * 32 + I] = had(v / s) * sig(q[Y * 8192 + h * 512 + 256 + j * 32 + I]);
}

/* RDNA4 WMMA. A lane supplies eight adjacent K values for one weight
 * row and one token. Its eight accumulators span half the output rows. */
typedef half h8 __attribute__((ext_vector_type(8)));
typedef float f8 __attribute__((ext_vector_type(8)));
/* Q8 scales are binary16 and signed bytes are exactly representable
 * in binary16. A packed half multiply rounds once, as in the original
 * float product followed by conversion to the WMMA operand. */
static inline h8 load8(B p, unsigned type, unsigned j) {
  h8 a;
  if (type == 12 || type == 13) {
    p += (j / 256) * (type == 12 ? 144 : 176);
    unsigned g = (j / 32) & 7, l = j & 31;
    B s = p + 4;
    int sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
    int mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    float d = hf(p) * sc, b = hf(p + 2) * mn;
    B q = p + (type == 12 ? 16 : 48) + 32 * (g / 2) + l;
#pragma unroll
    for (unsigned u = 0; u < 2; u++) {
      unsigned v = (*(U)(q + 4 * u) >> (4 * (g & 1))) & 0x0f0f0f0f;
      if (type == 13)
        v |= ((*(U)(p + 16 + l + 4 * u) >> g) & 0x01010101) << 4;
#pragma unroll
      for (unsigned k = 0; k < 4; k++)
        a[4 * u + k] = d * ((v >> (8 * k)) & 31) - b;
    }
  } else if (type == 14) {
    p += 210 * (j / 256);
    unsigned i = j % 256, h = i / 128, g = i / 32 % 4, l = i % 32;
    float d = hf(p + 208) * ((G signed char *)p)[192 + i / 16];
#pragma unroll
    for (unsigned u = 0; u < 2; u++) {
      unsigned lo = ie_rq_a32(p, 64 * h + 32 * (g % 2) + l + 4 * u);
      unsigned hi = ie_rq_a32(p, 128 + 32 * h + l + 4 * u);
      unsigned v = ((lo >> (4 * (g / 2))) & 0x0f0f0f0f) | (((hi >> (2 * g)) & 0x03030303) << 4);
#pragma unroll
      for (unsigned k = 0; k < 4; k++)
        a[4 * u + k] = d * ((int)((v >> (8 * k)) & 63) - 32);
    }
  } else if (type == 8) {
    p += 34 * (j / 32);
    float d = hf(p);
    typedef signed char c8 __attribute__((ext_vector_type(8), aligned(2)));
    a = __builtin_convertvector(*(G c8 *)(p + 2 + j % 32), h8) * (half)d;
  } else {
#pragma unroll
    for (unsigned k = 0; k < 8; k++)
      a[k] = weight(p, type, j + k);
  }
  return a;
}

/* AMD RDNA4 GEMM schedule adapted to compressed K-major rows.
 * Four waves cover 64x64, each consuming four 16x16 fragments.
 * Pad LDS rows by a 128-bit vector. Prefetch the next K slice into
 * registers while the current slice feeds the matrix instructions. */
static inline h8 input8(F x) {
  typedef float f4 __attribute__((ext_vector_type(4)));
  f4 a = *(G f4 *)x, b = *(G f4 *)(x + 4);
  return __builtin_convertvector(__builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7), h8);
}
#define DENSE(name, type)                                                                                              \
  K name(B p, F x, F y, unsigned n, unsigned m, unsigned bytes, unsigned T) {                                          \
    static LDS h8 wa[64][5], xb[64][5];                                                                                \
    unsigned r = X * 64 + L / 4, t = Y * 64 + L / 4, k = L % 4;                                                        \
    unsigned wr = (L / 32 % 2) * 32 + I % 16, wt = (L / 64) * 32 + I % 16, h = I / 16;                                 \
    f8 acc[2][2] = {0};                                                                                                \
    h8 a[2], b[2];                                                                                                     \
    _Pragma("unroll") for (unsigned u = 0; u < 2; u++) {                                                               \
      a[u] = load8(p + (unsigned long long)(r + 32 * u < m ? r + 32 * u : 0) * bytes, type, 8 * k);                    \
      b[u] = input8(x + (t + 32 * u < T ? t + 32 * u : 0) * n + 8 * k);                                                \
    }                                                                                                                  \
    for (unsigned j = 0; j < n; j += 32) {                                                                             \
      SYNC();                                                                                                          \
      _Pragma("unroll") for (unsigned u = 0; u < 2; u++) {                                                             \
        wa[L / 4 + 32 * u][k] = a[u];                                                                                  \
        xb[L / 4 + 32 * u][k] = b[u];                                                                                  \
      }                                                                                                                \
      SYNC();                                                                                                          \
      _Pragma("unroll") for (unsigned z = 0; z < 2; z++) {                                                             \
        h8 aa[2], bb[2];                                                                                               \
        _Pragma("unroll") for (unsigned u = 0; u < 2; u++) {                                                           \
          aa[u] = wa[wr + 16 * u][2 * z + h];                                                                          \
          bb[u] = xb[wt + 16 * u][2 * z + h];                                                                          \
        }                                                                                                              \
        if (j + 32 < n) {                                                                                              \
          a[z] = load8(p + (unsigned long long)(r + 32 * z < m ? r + 32 * z : 0) * bytes, type, j + 32 + 8 * k);       \
          b[z] = input8(x + (t + 32 * z < T ? t + 32 * z : 0) * n + j + 32 + 8 * k);                                   \
        }                                                                                                              \
        _Pragma("unroll") for (unsigned u = 0; u < 2; u++) _Pragma("unroll") for (unsigned v = 0; v < 2; v++)          \
            acc[u][v] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aa[u], bb[v], acc[u][v]);                     \
      }                                                                                                                \
    }                                                                                                                  \
    _Pragma("unroll") for (unsigned u = 0; u < 2; u++) _Pragma("unroll") for (unsigned v = 0; v < 2; v++) {            \
      unsigned row = X * 64 + wr + 16 * u - I % 16 + 8 * h, token = Y * 64 + wt + 16 * v;                              \
      if (token < T)                                                                                                   \
        for (unsigned q = 0; q < 8; q++)                                                                               \
          if (row + q < m)                                                                                             \
            y[token * m + row + q] = acc[u][v][q];                                                                     \
    }                                                                                                                  \
  }
DENSE(dense0, 0)
DENSE(dense8, 8)
DENSE(dense12, 12)
DENSE(dense13, 13)
DENSE(dense14, 14)
DENSE(dense30, 30)

/* Eight adjacent elements share block metadata. Specialize by GGUF type
 * so the compiler can hoist scales and combine adjacent memory reads. */
#define DOT(name, type)                                                                                                \
  K name(B p, F x, F y, U route, unsigned n, unsigned m, unsigned bytes, unsigned mode) {                              \
    unsigned r = W;                                                                                                    \
    if (r >= m)                                                                                                        \
      return;                                                                                                          \
    unsigned e = mode ? route[Y * 8 + Z] : 0;                                                                          \
    p += ((unsigned long long)e * m + r) * bytes;                                                                      \
    x += (mode == 2 ? Y * 8 + Z : Y) * n;                                                                              \
    float a = 0;                                                                                                       \
    for (unsigned j = I * 8; j < n; j += 256) {                                                                        \
      h8 v = load8(p, type, j);                                                                                        \
      _Pragma("unroll") for (unsigned k = 0; k < 8; k++) a += (type == 0 ? ((F)p)[j + k] : (float)v[k]) * x[j + k];    \
    }                                                                                                                  \
    a = sum(a);                                                                                                        \
    if (!I)                                                                                                            \
      y[(mode ? Y * 8 + Z : Y) * m + r] = a;                                                                           \
  }
DOT(dot0, 0)
DOT(dot8, 8)
DOT(dot12, 12)
DOT(dot13, 13)
DOT(dot14, 14)
DOT(dot23, 23)
DOT(dot30, 30)

/* Compact routed token slots into tiles of sixteen per expert. The first
 * word counts tiles. Each record carries expert, count and original slots. */
K clearwork(U list) {
  if (!L)
    *list = 0;
}
K groupwork(U ids, U list, unsigned T) {
  static LDS unsigned count, slots[1024], offset;
  if (!L)
    count = 0;
  SYNC();
  for (unsigned j = L; j < 8 * T; j += 256)
    if (ids[j] == X)
      slots[__atomic_fetch_add(&count, 1, 0)] = j;
  SYNC();
  if (!L)
    offset = __atomic_fetch_add(list, (count + 15) / 16, 0);
  SYNC();
  for (unsigned slot = L; slot < count; slot += 256) {
    U rec = list + 1 + 18 * (offset + slot / 16);
    rec[2 + slot % 16] = slots[slot];
    if (!(slot % 16)) {
      rec[0] = X;
      rec[1] = count - slot < 16 ? count - slot : 16;
    }
  }
}
static inline float iqscale(B p, unsigned t, unsigned s, unsigned *w, float *d1, unsigned halfwave,
                            __attribute__((address_space(3))) unsigned *lut) {
  unsigned aux = t == 18 ? ie_rq_a32(p, 66 + 4 * s) : 0;
  unsigned high = t == 18 ? 0 : p[66 + s];
  unsigned signs = t == 18 ? 0 : ie_rq_a32(p, (t == 21 ? 74 : 34) + 4 * s);
#pragma unroll
  for (unsigned z = 0; z < 2; z++) {
    unsigned l = 2 * z + halfwave;
    ie_rq_u64 mask = t == 18 ? ((__attribute__((address_space(3))) ie_rq_u64 *)(lut + 256))[(aux >> (7 * l)) & 127]
                             : ie_rq_mask8(ie_byte(signs, l));
    unsigned a, b;
    if (t == 22) {
      ie_rq_u64 g = ie_rq_iq2s_grid[p[2 + 4 * s + l] | (((high >> (2 * l)) & 3) << 8)];
      a = g;
      b = g >> 32;
    } else {
      unsigned pair = ie_rq_a16(p, 2 + 8 * s + 2 * l), i = pair & 255, j = pair >> 8;
      a = t == 18 ? lut[i] : lut[i | (((high >> (2 * l)) & 1) << 8)];
      b = t == 18 ? lut[j] : lut[j | (((high >> (2 * l + 1)) & 1) << 8)];
    }
    w[2 * l] = ie_rq_ssign(a, (unsigned)mask);
    w[2 * l + 1] = ie_rq_ssign(b, mask >> 32);
  }
  float d = hf(p);
  *d1 = 0;
  if (t == 18)
    return d * (.5f + (aux >> 28)) * .5f;
  if (t == 21)
    return d * (1 + 2 * ((p[106 + s / 2] >> (4 * (s % 2))) & 15));
  *d1 = d * (.5f + (p[74 + s] >> 4)) * .25f;
  return d * (.5f + (p[74 + s] & 15)) * .25f;
}

/* Same operand order and split IQ2_S scales as ie_gemm_raw.inc.
 * One wave per 16 rows and up to 16 routed tokens. Each lane decodes
 * just its two 8-byte fragments. The accumulator stays in registers. */
typedef int i2v __attribute__((ext_vector_type(2)));
typedef int i8v __attribute__((ext_vector_type(8)));
#define GROUP(name, type, bs)                                                                                          \
  K name(B p, B q, F y, U list, unsigned n, unsigned m, unsigned bytes, unsigned mode) {                               \
    unsigned row = 16 * (X * 4 + L / 32) + I % 16, h = I / 16;                                                         \
    if (Y >= *list || row >= m)                                                                                        \
      return;                                                                                                          \
    static LDS ie_rq_u64 table[256];                                                                                   \
    __attribute__((address_space(3))) unsigned *lut = (__attribute__((address_space(3))) unsigned *)table;             \
    if (type == 18) {                                                                                                  \
      lut[L] = ie_rq_iq3xxs_grid[L];                                                                                   \
      lut[L + 128] = ie_rq_iq3xxs_grid[L + 128];                                                                       \
      table[128 + L] = ie_rq_ksigns64[L];                                                                              \
    }                                                                                                                  \
    if (type == 21)                                                                                                    \
      for (unsigned i = L; i < 512; i += 128)                                                                          \
        lut[i] = ie_rq_iq3s_grid[i];                                                                                   \
    SYNC();                                                                                                            \
    U rec = list + 1 + 18 * Y;                                                                                         \
    unsigned count = rec[1], slot = rec[2 + (I % 16 < count ? I % 16 : 0)];                                            \
    p += ((unsigned long long)rec[0] * m + row) * bytes;                                                               \
    B x = q + (mode == 2 ? slot : slot / 8) * (n + n / 4);                                                             \
    f8 acc = {0};                                                                                                      \
    i8v zero = {0};                                                                                                    \
    _Pragma("unroll 4") for (unsigned j = 0; j < n / 32; j++) {                                                        \
      unsigned w[8];                                                                                                   \
      float d1, d = iqscale(p + j / 8 * bs, type, j % 8, w, &d1, h, lut);                                              \
      i2v a = *(G i2v *)(x + 32 * j + 8 * h), b = *(G i2v *)(x + 32 * j + 16 + 8 * h);                                 \
      i2v v = {w[2 * h], w[2 * h + 1]}, u = {w[4 + 2 * h], w[5 + 2 * h]};                                              \
      i8v lo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, a, 1, v, zero, 0);                                  \
      i8v hi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, b, 1, u, type == 22 ? zero : lo, 0);                \
      f8 z = type == 22 ? __builtin_convertvector(lo, f8) * d + __builtin_convertvector(hi, f8) * d1                   \
                        : __builtin_convertvector(hi, f8) * d;                                                         \
      float dx = ((F)(x + n))[j];                                                                                      \
      _Pragma("unroll") for (unsigned k = 0; k < 8; k++) acc[k] += z[k] * sh(dx, 8 * h + k);                           \
    }                                                                                                                  \
    _Pragma("unroll") for (unsigned k = 0; k < 8; k++) if (8 * h + k < count) y[rec[2 + 8 * h + k] * m + row] =        \
        acc[k];                                                                                                        \
  }
GROUP(group18, 18, 98)
GROUP(group21, 21, 110)
GROUP(group22, 22, 82)

/* Project the same routed activation tile through both expert matrices.
 * Each projection retains its own WMMA output and ordered FP32 accumulation. */
static inline f8 expert_term(B wrow, unsigned type, unsigned bs, unsigned j, unsigned h,
                             __attribute__((address_space(3))) unsigned *lut, i2v a, i2v b) {
  unsigned w[8];
  float d1, d = iqscale(wrow + j / 8 * bs, type, j % 8, w, &d1, h, lut);
  i2v v = {w[2 * h], w[2 * h + 1]}, u = {w[4 + 2 * h], w[5 + 2 * h]};
  i8v zero = {0};
  i8v lo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, a, 1, v, zero, 0);
  i8v hi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, b, 1, u, type == 22 ? zero : lo, 0);
  return type == 22 ? __builtin_convertvector(lo, f8) * d + __builtin_convertvector(hi, f8) * d1
                    : __builtin_convertvector(hi, f8) * d;
}

static inline void expert_pair(B gate, B up, B quant, F yg, F yu, U list, unsigned n, unsigned m, unsigned bytes,
                               unsigned type, unsigned bs, unsigned activate, __attribute__((address_space(3))) ie_rq_u64 *table) {
  unsigned row = 16 * (X * 4 + L / 32) + I % 16, h = I / 16;
  if (Y >= *list || row >= m)
    return;
  __attribute__((address_space(3))) unsigned *lut = (__attribute__((address_space(3))) unsigned *)table;
  if (type == 18) {
    lut[L] = ie_rq_iq3xxs_grid[L];
    lut[L + 128] = ie_rq_iq3xxs_grid[L + 128];
    table[128 + L] = ie_rq_ksigns64[L];
    SYNC();
  }
  U rec = list + 1 + 18 * Y;
  unsigned count = rec[1], slot = rec[2 + (I % 16 < count ? I % 16 : 0)];
  unsigned long long start = ((unsigned long long)rec[0] * m + row) * bytes;
  B x = quant + (slot / 8) * (n + n / 4);
  f8 ag = {0}, au = {0};
#pragma unroll 2
  for (unsigned j = 0; j < n / 32; j++) {
    i2v a = *(G i2v *)(x + 32 * j + 8 * h), b = *(G i2v *)(x + 32 * j + 16 + 8 * h);
    float dx = ((F)(x + n))[j];
    f8 zg = expert_term(gate + start, type, bs, j, h, lut, a, b);
    f8 zu = expert_term(up + start, type, bs, j, h, lut, a, b);
#pragma unroll
    for (unsigned k = 0; k < 8; k++) {
      float scale = sh(dx, 8 * h + k);
      ag[k] += zg[k] * scale;
      au[k] += zu[k] * scale;
    }
  }
#pragma unroll
  for (unsigned k = 0; k < 8; k++)
    if (8 * h + k < count) {
      unsigned index = rec[2 + 8 * h + k] * m + row;
      if (activate) {
        yg[index] = sil(ag[k]) * au[k];
      } else {
        yg[index] = ag[k];
        yu[index] = au[k];
      }
    }
}
K gateup18(B gate, B up, B q, F yg, F yu, U list, unsigned n, unsigned m, unsigned bytes) {
  static LDS ie_rq_u64 table[256];
  expert_pair(gate, up, q, yg, yu, list, n, m, bytes, 18, 98, 0, table);
}
K gateup22(B gate, B up, B q, F yg, F yu, U list, unsigned n, unsigned m, unsigned bytes) {
  expert_pair(gate, up, q, yg, yu, list, n, m, bytes, 22, 82, 0, 0);
}

typedef struct {
  unsigned aux, first, second;
} iq3_metadata;

static inline iq3_metadata iq3_read_metadata(B block, unsigned sub, unsigned h) {
  unsigned offset = 2 + 8 * sub + 2 * h;
  iq3_metadata result = {ie_rq_a32(block, 66 + 4 * sub), ie_rq_a16(block, offset),
                         ie_rq_a16(block, offset + 4)};
  return result;
}

static inline f8 iq3_term(iq3_metadata meta, float block_scale, unsigned h,
                          __attribute__((address_space(3))) unsigned *lut, i2v a, i2v b) {
  i2v w[2];
#pragma unroll
  for (unsigned z = 0; z < 2; ++z) {
    unsigned l = 2 * z + h, pair = z ? meta.second : meta.first;
    ie_rq_u64 signs = ((__attribute__((address_space(3))) ie_rq_u64 *)(lut + 256))[(meta.aux >> (7 * l)) & 127];
    w[z] = (i2v){ie_rq_ssign(lut[pair & 255], (unsigned)signs), ie_rq_ssign(lut[pair >> 8], signs >> 32)};
  }
  i8v zero = {0};
  i8v lo = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, a, 1, w[0], zero, 0);
  i8v hi = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(1, b, 1, w[1], lo, 0);
  float d = block_scale * (.5f + (meta.aux >> 28)) * .5f;
  return __builtin_convertvector(hi, f8) * d;
}

K act18(B gate, B up, B q, F yg, F yu, U list, unsigned n, unsigned m, unsigned bytes) {
  static LDS ie_rq_u64 table[256];
  if (n % 256) {
    expert_pair(gate, up, q, yg, yu, list, n, m, bytes, 18, 98, 1, table);
    return;
  }
  if (Y >= *list) return;
  __attribute__((address_space(3))) unsigned *lut = (__attribute__((address_space(3))) unsigned *)table;
  lut[L] = ie_rq_iq3xxs_grid[L];
  lut[L + 128] = ie_rq_iq3xxs_grid[L + 128];
  table[128 + L] = ie_rq_ksigns64[L];
  SYNC();
  unsigned row = 16 * (X * 4 + L / 32) + I % 16, h = I / 16;
  if (row >= m) return;
  U rec = list + 1 + 18 * Y;
  unsigned count = rec[1], slot = rec[2 + (I % 16 < count ? I % 16 : 0)];
  unsigned long long start = ((unsigned long long)rec[0] * m + row) * bytes;
  B x = q + (slot / 8) * (n + n / 4);
  f8 ag = {0}, au = {0};
  for (unsigned block = 0; block < n / 256; ++block) {
    B gblock = gate + start + block * 98;
    B ublock = up + start + block * 98;
    float gd = hf(gblock), ud = hf(ublock);
#pragma unroll 1
    for (unsigned sub = 0; sub < 8; sub += 2) {
      iq3_metadata ge = iq3_read_metadata(gblock, sub, h), go = iq3_read_metadata(gblock, sub + 1, h);
      iq3_metadata ue = iq3_read_metadata(ublock, sub, h), uo = iq3_read_metadata(ublock, sub + 1, h);
#pragma unroll
      for (unsigned parity = 0; parity < 2; ++parity) {
        unsigned j = block * 8 + sub + parity;
        i2v a = *(G i2v *)(x + 32 * j + 8 * h), b = *(G i2v *)(x + 32 * j + 16 + 8 * h);
        float dx = ((F)(x + n))[j];
        f8 zg = iq3_term(parity ? go : ge, gd, h, lut, a, b);
        f8 zu = iq3_term(parity ? uo : ue, ud, h, lut, a, b);
#pragma unroll
        for (unsigned k = 0; k < 8; ++k) {
          float scale = sh(dx, 8 * h + k);
          ag[k] += zg[k] * scale;
          au[k] += zu[k] * scale;
        }
      }
    }
  }
#pragma unroll
  for (unsigned k = 0; k < 8; ++k)
    if (8 * h + k < count) yg[rec[2 + 8 * h + k] * m + row] = sil(ag[k]) * au[k];
}

/* Shift final target residuals by one token, including chunk boundaries. */
K shift4(F previous, F target, F shifted, F embed, F compact) {
  unsigned j = X * 256 + L;
  shifted[Y * 8192 + j] = (Y ? target + (Y - 1) * 8192 : previous)[j];
  if (j < 2048)
    compact[Y * 2048 + j] = embed[Y * 2048 + j];
}
K concat4(F e, F h, F dst) {
  unsigned j = X * 256 + L;
  dst[Y * 16384 + j] = (j & 2048) ? h[Y * 8192 + (j / 4096) * 2048 + j % 2048] : e[Y * 2048 + j % 2048];
}
/* Verify two positions with a single fetch of each dense weight block. */
#define PAIR(name, type)                                                                                               \
  K name(B p, F x, F y, unsigned n, unsigned m, unsigned bytes) {                                                      \
    if (W >= m)                                                                                                        \
      return;                                                                                                          \
    p += (unsigned long long)W * bytes;                                                                                \
    float a = 0, b = 0;                                                                                                \
    _Pragma("unroll 2") for (unsigned j = I * 8; j < n; j += 256) {                                                    \
      h8 v = load8(p, type, j);                                                                                        \
      f8 x0 = *(G f8 *)(x + j), x1 = *(G f8 *)(x + n + j);                                                             \
      _Pragma("unroll") for (unsigned k = 0; k < 8; k++) {                                                             \
        float w = type == 0 ? ((F)p)[j + k] : (float)v[k];                                                             \
        a += w * x0[k];                                                                                                \
        b += w * x1[k];                                                                                                \
      }                                                                                                                \
    }                                                                                                                  \
    a = sum(a);                                                                                                        \
    b = sum(b);                                                                                                        \
    if (!I) {                                                                                                          \
      y[W] = a;                                                                                                        \
      y[m + W] = b;                                                                                                    \
    }                                                                                                                  \
  }
PAIR(pair0, 0)
PAIR(pair8, 8)
PAIR(pair12, 12)
PAIR(pair13, 13)
PAIR(pair14, 14)
PAIR(pair30, 30)

/* Reduce the vocabulary on device. Preserve first-index ties and propagate
 * invalid logits so host error checks still catch numerical failures. */
static inline unsigned better(F x, unsigned a, unsigned b) {
  float u = x[a], v = x[b];
  if (!__builtin_isfinite(u))
    return a;
  if (!__builtin_isfinite(v))
    return b;
  return v > u || (v == u && b < a) ? b : a;
}
K winners(F logits, U scratch, U out, unsigned final, U map, unsigned n) {
  static LDS unsigned idx[256];
  F x = logits + Y * 248320;
  U tmp = scratch + Y * 256;
  unsigned i = L + 256 * X;
  unsigned a = final ? tmp[L] : (i < n ? i : 0);
  if (!final)
    for (i += 65536; i < n; i += 65536)
      a = better(x, a, i);
  idx[L] = a;
  SYNC();
  for (unsigned d = 128; d; d /= 2) {
    if (L < d)
      idx[L] = better(x, idx[L], idx[L + d]);
    SYNC();
  }
  if (!L) {
    if (final)
      out[Y] = __builtin_isfinite(x[idx[0]]) ? (map ? map[idx[0]] : idx[0]) : ~0u;
    else
      tmp[X] = idx[0];
  }
}

/* Use the same exact candidate ordering as the main ie-serve kernels. */
#undef K
#define KERNEL __attribute__((amdgpu_kernel, visibility("protected"))) void
#define NT 256u
typedef unsigned u32;
#define lane() I
#define tid() L
#define tokid() Y
#define wgid() X
#define lbarrier() SYNC()
#define shfl_xor_f(a, m) sh(a, I ^ (m))
#include "ie_topk_shared.inc"

#define NARROW(name, type)                                                                                             \
  __attribute__((amdgpu_kernel, visibility("protected"))) void name(B p, F x, F y, unsigned n, unsigned m,             \
                                                                    unsigned bytes, unsigned T) {                      \
    unsigned base = X * 16, r = base + I % 16, t = Y * 16 + I % 16, h = I / 16;                                        \
    p += (unsigned long long)(r < m ? r : 0) * bytes;                                                                  \
    x += (t < T ? t : 0) * n;                                                                                          \
    f8 acc = {0};                                                                                                      \
    _Pragma("unroll 4") for (unsigned j = 0; j < n; j += 16) {                                                         \
      h8 a = load8(p, type, j + 8 * h), b = input8(x + j + 8 * h);                                                     \
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);                                               \
    }                                                                                                                  \
    if (t < T)                                                                                                         \
      for (unsigned q = 0; q < 8; q++)                                                                                 \
        if (base + 8 * h + q < m)                                                                                      \
          y[t * m + base + 8 * h + q] = acc[q];                                                                        \
  }
NARROW(narrow0, 0)
NARROW(narrow8, 8)
NARROW(narrow12, 12)
NARROW(narrow13, 13)
NARROW(narrow14, 14)
NARROW(narrow30, 30)

#undef K
#define K __attribute__((amdgpu_kernel, visibility("protected"))) void
#define IQDOT(name, sub, bs)                                                                                           \
  K name(B p, B q, F y, U route, unsigned n, unsigned m, unsigned bytes, unsigned mode) {                              \
    unsigned row = W, slot = 8 * Y + Z;                                                                                \
    p += ((unsigned long long)route[slot] * m + row) * bytes;                                                          \
    q += (mode == 2 ? slot : Y) * (n + n / 4);                                                                         \
    float a = 0;                                                                                                       \
    for (unsigned j = I; j < n / 32; j += 32)                                                                          \
      a += sub(p, j / 8 * bs, q, n / 32, j);                                                                           \
    a = sum(a);                                                                                                        \
    if (!I)                                                                                                            \
      y[slot * m + row] = a;                                                                                           \
  }
K iq18(B p, B q, F y, U route, unsigned n, unsigned m, unsigned bytes, unsigned mode) {
  static LDS ie_rq_u64 lut[256];
  ((__attribute__((address_space(3))) unsigned *)lut)[L] = ie_rq_iq3xxs_grid[L];
  if (L < 128)
    lut[L + 128] = ie_rq_ksigns64[L];
  SYNC();
  unsigned slot = 8 * Y + Z;
  p += ((unsigned long long)route[slot] * m + W) * bytes;
  q += (mode == 2 ? slot : Y) * (n + n / 4);
  float a = 0;
  for (unsigned j = I; j < n / 32; j += 32)
    a += ie_rq_sub_iq3xxs_lds(p, j / 8 * 98, q, n / 32, j, lut);
  a = sum(a);
  if (!I)
    y[slot * m + W] = a;
}
IQDOT(iq21, ie_rq_sub_iq3s, 110)
IQDOT(iq22, ie_rq_sub_iq2s, 82)

/* The target samples over all rows. Only the draft may use this list.
 * Include the low token IDs, the special-token tail and the two most
 * likely rows of every remaining sixteen under the previous target.
 * Rebuild it from the current distribution, without language tables. */
/* 24576 core + 512 tail + 2 * 13952 dynamic = 52992 draft rows. */
K shortlist(F logits, U map) {
  unsigned i = X * 256 + L;
  if (i < 24576) {
    map[i] = i;
    return;
  }
  if (i < 25088) {
    map[i] = 248320 - 512 + i - 24576;
    return;
  }
  unsigned first = 24576 + 16 * (i - 25088);
  if (first >= 248320 - 512)
    return;
  unsigned a = first, b = first + 1;
  if (logits[b] > logits[a]) {
    a++;
    b--;
  }
  for (unsigned j = first + 2; j < first + 16; j++) {
    if (logits[j] > logits[a]) {
      b = a;
      a = j;
    } else if (logits[j] > logits[b])
      b = j;
  }
  map[25088 + 2 * (i - 25088)] = a;
  map[25089 + 2 * (i - 25088)] = b;
}
K draft_head(B p, F x, F y, U map, unsigned bytes) {
  unsigned row = W;
  if (row >= 52992)
    return;
  p += (unsigned long long)map[row] * bytes;
  float a = 0;
  for (unsigned j = 8 * I; j < 2048; j += 256) {
    h8 w = load8(p, 13, j);
#pragma unroll
    for (unsigned k = 0; k < 8; k++)
      a += (float)w[k] * x[j + k];
  }
  a = sum(a);
  if (!I)
    y[row] = a;
}
K expand4(F source, F dest) {
  unsigned j = X * 256 + L;
  dest[Y * 8192 + j] = source[Y * 2048 + j % 2048];
}

/* Eight waves share unpacked weights and activations on long prefill projections. */
static __attribute__((always_inline)) inline void wide_projection(B weights, F x, F y, unsigned tokens,
                                                          unsigned n, unsigned m, unsigned format, unsigned bytes) {
  enum { rows = 128, cols = 128, depth = 32, wrs = 4,
         wts = 2, nt = 32 * wrs * wts, fragments = depth / 8,
         rloads = rows * fragments / nt, tloads = cols * fragments / nt,
         nr = rows / (16 * wrs), nc = cols / (16 * wts) };
  static LDS h8 weight_tile[rows][fragments + 1], input_tile[cols][fragments + 1];
  unsigned wave = L / 32, lane_row = I % 16, half_wave = I / 16;
  unsigned mr = (wave % wrs) * (rows / wrs) + lane_row;
  unsigned tn = (wave / wrs) * (cols / wts) + lane_row;
  h8 wp[rloads], xp[tloads];
  f8 acc[nr][nc] = {0};
#pragma unroll
  for (unsigned i = 0; i < rloads; i++) {
    unsigned id = i * nt + L, row = X * rows + id / fragments;
    wp[i] = load8(weights + (unsigned long long)row * bytes, format, 8 * (id % fragments));
  }
#pragma unroll
  for (unsigned i = 0; i < tloads; i++) {
    unsigned id = i * nt + L, token = Y * cols + id / fragments;
    xp[i] = input8(x + (token < tokens ? token : 0) * n + 8 * (id % fragments));
  }
  for (unsigned k = 0; k < n; k += depth) {
    SYNC();
#pragma unroll
    for (unsigned i = 0; i < rloads; i++) {
      unsigned id = i * nt + L;
      weight_tile[id / fragments][id % fragments] = wp[i];
    }
#pragma unroll
    for (unsigned i = 0; i < tloads; i++) {
      unsigned id = i * nt + L;
      input_tile[id / fragments][id % fragments] = xp[i];
    }
    SYNC();
#pragma unroll
    for (unsigned z = 0; z < depth / 16; z++) {
      h8 a[nr], b[nc];
#pragma unroll
      for (unsigned i = 0; i < nr; i++) a[i] = weight_tile[mr + 16 * i][2 * z + half_wave];
#pragma unroll
      for (unsigned i = 0; i < nc; i++) b[i] = input_tile[tn + 16 * i][2 * z + half_wave];
      if (k + depth < n) {
#pragma unroll
        for (unsigned i = z; i < rloads; i += depth / 16) {
          unsigned id = i * nt + L, row = X * rows + id / fragments;
          wp[i] = load8(weights + (unsigned long long)row * bytes, format, k + depth + 8 * (id % fragments));
        }
#pragma unroll
        for (unsigned i = z; i < tloads; i += depth / 16) {
          unsigned id = i * nt + L, token = Y * cols + id / fragments;
          xp[i] = input8(x + (token < tokens ? token : 0) * n + k + depth + 8 * (id % fragments));
        }
      }
#pragma unroll
      for (unsigned i = 0; i < nr; i++) {
#pragma unroll
        for (unsigned j = 0; j < nc; j++)
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[i], b[j], acc[i][j]);
      }
    }
  }
#pragma unroll
  for (unsigned i = 0; i < nr; i++) {
#pragma unroll
    for (unsigned j = 0; j < nc; j++) {
      unsigned row = X * rows + mr - lane_row + 16 * i + 8 * half_wave;
      unsigned token = Y * cols + tn + 16 * j;
      if (token < tokens) {
#pragma unroll
        for (unsigned v = 0; v < 8; v++) y[token * m + row + v] = acc[i][j][v];
      }
    }
  }
}
K qkv_prefill(B weights, F x, F y, unsigned tokens) {
  wide_projection(weights, x, y, tokens, 2048, 12288, 12, 1152);
}

K wide14(B weights, F x, F y, unsigned tokens) {
  wide_projection(weights, x, y, tokens, 4096, 2048, 14, 3360);
}

K wide8(B weights, F x, F y, unsigned tokens) {
  wide_projection(weights, x, y, tokens, 4096, 2048, 8, 4352);
}

K wide12(B weights, F x, F y, unsigned tokens) {
  wide_projection(weights, x, y, tokens, 4096, 2048, 12, 2304);
}

/* Long shared Q5_K expert, 2048 input features and 512 output features. */
K shared_swiglu_q5(B gate, B up, F input, F output, unsigned tokens) {
  unsigned row_base = X * 16;
  unsigned lane_row = row_base + I % 16;
  unsigned token = Y * 16 + I % 16;
  unsigned half_lane = I / 16;
  const unsigned weight_stride = (2048 / 256) * 176;
  gate += lane_row * weight_stride;
  up += lane_row * weight_stride;
  input += (token < tokens ? token : 0) * 2048;
  f8 gate_acc = {0}, up_acc = {0};
#pragma unroll 4
  for (unsigned k = 0; k < 2048; k += 16) {
    h8 activation = input8(input + k + 8 * half_lane);
    h8 wg = load8(gate, 13, k + 8 * half_lane);
    h8 wu = load8(up, 13, k + 8 * half_lane);
    gate_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wg, activation, gate_acc);
    up_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(wu, activation, up_acc);
  }
  if (token < tokens) {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      unsigned at = token * 512 + row_base + 8 * half_lane + i;
      output[at] = sil(gate_acc[i]) * up_acc[i];
    }
  }
}

/* Prefetch the following timestep while keeping the FP32 state and the
 * reference XOR reduction tree assigned to exactly the same four rows. */
typedef float v4delta23 __attribute__((ext_vector_type(4)));
typedef struct {
  float q[4], k[4], decay, beta, scale;
  v4delta23 v;
} input_delta23;
static inline __attribute__((always_inline)) input_delta23 fetch_delta23(
    const G float *x, const G float *ba, const G float *scale, unsigned row, unsigned h, unsigned t) {
  input_delta23 n;
  const G float *src=x+t*8192+(h%16)*128+I;
  for(unsigned z=0;z<4;z++){
    n.q[z]=src[32*z];
    n.k[z]=src[2048+32*z];
  }
  n.v=*(const G v4delta23 *)(x+t*8192+4096+row);
  n.beta=ba[t*64+h];n.decay=ba[t*64+32+h];n.scale=scale[t*16+h%16];
  return n;
}
K delta23(const G float *restrict x,const G float *restrict ba,const G float *restrict scale,
          G float *restrict state,G float *restrict out,unsigned T,G float *restrict undo,unsigned verify){
  if(!T)return;
  unsigned row=4*W,h=row/128;
  float st[4][4];
  for(unsigned u=0;u<4;u++)for(unsigned z=0;z<4;z++)st[u][z]=state[(row+u)*128+I+32*z];
  input_delta23 cur=fetch_delta23(x,ba,scale,row,h,0);
#pragma clang loop unroll(disable)
  for(unsigned t=0;t<T;t++){
    input_delta23 next;
    if(t+1<T)next=fetch_delta23(x,ba,scale,row,h,t+1);
    v4delta23 result;
#pragma unroll
    for(unsigned u=0;u<4;u++){
      float v=0,y=0;
      for(unsigned z=0;z<4;z++){st[u][z]*=cur.decay;v+=st[u][z]*cur.k[z];}
      v=(cur.v[u]-sum(v))*cur.beta;
      for(unsigned z=0;z<4;z++){st[u][z]+=cur.k[z]*v;y+=st[u][z]*cur.q[z];}
      if(!t && verify)for(unsigned z=0;z<4;z++)undo[(row+u)*128+I+32*z]=st[u][z];
      result[u]=cur.scale*sum(y);
    }
    if(!I)*(G v4delta23 *)(out+t*4096+row)=result;
    if(t+1<T)cur=next;
  }
  for(unsigned u=0;u<4;u++)for(unsigned z=0;z<4;z++)state[(row+u)*128+I+32*z]=st[u][z];
}

/* Four projection channels share their input. A wave keeps all four
 * FP32 fragments for the same feature and token, for an ordered mix. */
K hc_up_mix28(B weights, F low, F normed, F output, unsigned T) {
  static LDS h8 wa[64][5], xb[64][5];
  unsigned stripe = L / 4, k = L % 4;
  unsigned feature = 16 * X + stripe % 16;
  unsigned row = (stripe / 16) * 2048 + feature;
  unsigned token0 = 64 * Y + stripe;
  unsigned wave = L / 32, lane = I % 16, halfwave = I / 16;
  f8 acc[4] = {0};
  h8 a[2], b[2];
#pragma unroll
  for (unsigned side = 0; side < 2; ++side) {
    unsigned token = token0 + 32 * side;
    a[side] = load8(weights + (row + 4096 * side) * 210, 14, 8 * k);
    b[side] = input8(low + (token < T ? token : 0) * 256 + 8 * k);
  }
  for (unsigned j = 0; j < 256; j += 32) {
    SYNC();
#pragma unroll
    for (unsigned side = 0; side < 2; ++side) {
      wa[stripe + 32 * side][k] = a[side];
      xb[stripe + 32 * side][k] = b[side];
    }
    SYNC();
#pragma unroll
    for (unsigned z = 0; z < 2; ++z) {
      h8 bv = xb[wave * 16 + lane][2 * z + halfwave];
      if (j + 32 < 256) {
        unsigned token = token0 + 32 * z;
        a[z] = load8(weights + (row + 4096 * z) * 210, 14, j + 32 + 8 * k);
        b[z] = input8(low + (token < T ? token : 0) * 256 + j + 32 + 8 * k);
      }
#pragma unroll
      for (unsigned h = 0; h < 4; ++h) {
        h8 av = wa[h * 16 + lane][2 * z + halfwave];
        acc[h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bv, acc[h]);
      }
    }
  }
  unsigned token = 64 * Y + 16 * wave + lane;
  if (token >= T) return;
  unsigned outrow = 16 * X + 8 * halfwave;
#pragma unroll
  for (unsigned q = 0; q < 8; ++q) {
    float value = 0.0f;
#pragma unroll
    for (unsigned h = 0; h < 4; ++h)
      value += normed[token * 8192 + h * 2048 + outrow + q] * sig(acc[h][q]);
    output[token * 2048 + outrow + q] = 0.25f * value;
  }
}
