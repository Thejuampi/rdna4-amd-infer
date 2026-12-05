#include <errno.h>
#include <pthread.h>
#include <semaphore.h>
/* Qwen4-35B-A3B text execution for ie-serve. Included in hip.c to share
 * the engine's HIP loader, accounting, GGUF reader and generation API. */
typedef struct {
  void *p;
  unsigned t, n, m, bytes;
} q4mat;
typedef struct {
  q4mat norm, down, up;
} q4hc;
typedef struct {
  q4hc att, ff;
  q4mat q, k, v, o, qn, kn, iq, ik, iqn, ikn, ba, a, bias, conv, norm;
  q4mat router, sg, eg, eu, ed, g, u, d;
  void *undo, *state, *hist, *cold, *kv, *pool;
} q4layer;
struct q4job;
typedef struct {
  pthread_t thread;
  sem_t request, done;
  struct q4job *job;
  int started;
} q4worker;

typedef struct {
  backend base;
  q4worker row_worker;
  hipModule_t mod;
  gguf_file ple;
  const gguf_tensor *table, *embed;
  uint64_t mul[3], off[16], size[16];
  q4layer l[41];
  q4mat en, hn, eh;
  q4hc mend;
  unsigned mtp, verify, pending, proposal, prior[2], tried, hits;
  float *hidden, *mx, *emb;
  void *pinned[260];
  unsigned npin, hot, pages, index_pages;
  unsigned char *arena;
  size_t left;
  unsigned *scratch, *best, selected, other;
  unsigned *short_map, short_mode, misses;
  float *draft_logits, *cv, *ov;
  unsigned *ci, *oi;
  q4hc end;
  q4mat head, pk, pv, pkn, pqn, pcn, pc;
  void *alloc[4096], *hosthead;
  unsigned count, ctx, T, pos, prev[2], stride;
  size_t bytes;
  hipStream_t stream;
  unsigned char *state, *undo;
  size_t state_bytes;
  void *graph_exec[13], *position;
  int graphs;
  float *x, *norm, *low, *inj, *up, *in, *a, *c, *d, *e, *f, *g, *h, *j, *tmp, *logits, *freq, *phist;
  void *stage, *map, *list, *worklist, *quant, *ids, *scores, *sel;
  float *input, *ahead;
  unsigned ahead_ids[1024], ahead_prev[2], ahead_count;
  unsigned char *snap[4];
  unsigned saved[4][3];
  hipFunction_t fn[80];
} q4gpu;
static void *q4alloc(q4gpu *b, size_t n) {
  /* Suballocate small tensors to avoid thousands of WDDM allocations. */
  n = (n + 255) & ~(size_t)255;
  if (n <= 8 * 1024 * 1024) {
    if (n > b->left) {
      b->left = 32 * 1024 * 1024;
      b->arena = q4alloc(b, b->left);
    }
    void *part = b->arena;
    b->arena += n;
    b->left -= n;
    return part;
  }
  void *p = NULL;
  if (b->count >= 4096)
    ie_die("Qwen4 allocation limit");
  HIP(H.Malloc(&p, n));
  b->alloc[b->count++] = p;
  b->bytes += n;
  return p;
}
static const gguf_tensor *q4tensor(gguf_file *g, const char *name, unsigned n, unsigned m, unsigned e) {
  const gguf_tensor *w = gguf_tensor_find(g, name);
  if (!w || !w->n_dims || w->ne[0] != n || (w->n_dims > 1 ? w->ne[1] : 1) != m || (w->n_dims > 2 ? w->ne[2] : 1) != e ||
      w->n_dims > 3 || !w->nbytes || w->nbytes != ggml_nbytes(w->type, (uint64_t)n * m * e))
    ie_die("Qwen4 missing or invalid tensor %s", name);
  return w;
}
static q4mat q4load(q4gpu *b, gguf_file *g, int l, const char *s, unsigned n, unsigned m, unsigned e) {
  char name[160];
  if (l >= 0)
    snprintf(name, sizeof name, "blk.%d.%s", l, s);
  else
    snprintf(name, sizeof name, "%s", s);
  const gguf_tensor *w = q4tensor(g, name, n, m, e);
  switch (w->type) {
  case 0:
  case 1:
  case 8:
  case 12:
  case 13:
  case 14:
  case 18:
  case 21:
  case 22:
  case 23:
  case 30:
    break;
  default:
    ie_die("Qwen4 unsupported type %u for %s", w->type, name);
  }
  if ((m == 1 && w->type != 0) || (!strcmp(s, "ple_conv1d.weight") ? w->type != 1 : w->type == 1) ||
      (!strcmp(s, "ssm_conv1d.weight") && w->type != 0))
    ie_die("Qwen4 wrong vector format %s", name);
  void *p;
  if (l == 40 && e == 256 && getenv("IE_Q4_MTP_HOST") && atoi(getenv("IE_Q4_MTP_HOST"))) {
    HIP(H.HostMalloc(&p, w->nbytes, 0));
    b->pinned[b->npin++] = p;
    memcpy(p, w->data, w->nbytes);
  } else if (!strcmp(name, "output.weight") && getenv("IE_Q4_HOST_HEAD") && getenv("IE_Q4_HOST_HEAD")[0] == '1') {
    HIP(H.HostMalloc(&p, w->nbytes, 0));
    b->hosthead = p;
    memcpy(p, w->data, w->nbytes);
  } else {
    p = q4alloc(b, w->nbytes);
    HIP(H.Memcpy(p, w->data, w->nbytes, hipMemcpyHostToDevice));
  }
  return (q4mat){p, w->type, n, m, (unsigned)(w->nbytes / m / e)};
}
static void q4array(gguf_file *g, const char *key, uint64_t *out, unsigned n) {
  const gguf_kv *a = gguf_find(g, key);
  if (!a || a->type != GGUF_ARR || a->arr_n != n)
    ie_die("Qwen4 metadata %s", key);
  unsigned sz = a->arr_type == GGUF_I64 || a->arr_type == GGUF_U64   ? 8
                : a->arr_type == GGUF_I32 || a->arr_type == GGUF_U32 ? 4
                                                                     : 0;
  if (!sz)
    ie_die("Qwen4 array type %s", key);
  for (unsigned i = 0; i < n; i++)
    memcpy(out + i, a->arr_data + i * sz, sz);
}
static void q4weights(q4gpu *b, gguf_file *g) {
  const char *path = getenv("IE_QWEN4_ENGRAM");
  if (!path || !*path)
    ie_die("Set IE_QWEN4_ENGRAM to the Q8_0 Engram GGUF");
  gguf_open(&b->ple, path);
  b->table = q4tensor(&b->ple, "per_layer_token_embd.weight", 128, 160003584, 1);
  b->embed = q4tensor(g, "token_embd.weight", 2048, 248320, 1);
  if (b->table->type != 8 || b->embed->type != 20)
    ie_die("Qwen4 expects Q8_0 Engram and IQ4_NL input");
  q4array(g, "qwen4exp.ple.layer_multipliers", b->mul, 3);
  q4array(g, "qwen4exp.ple.head_offsets", b->off, 16);
  q4array(g, "qwen4exp.ple.head_vocab_sizes", b->size, 16);
  for (int i = 0; i < 16; i++)
    if (!b->size[i] || b->off[i] >= 160003584 || b->size[i] > 160003584 - b->off[i])
      ie_die("Qwen4 Engram bounds");
#define M(s, n, m) q4load(b, g, l, s ".weight", n, m, 1)
#define V(s, n) M(s, n, 1)
#define HC(s)                                                                                                          \
  (q4hc) { V(s "_norm", 8192), M(s "_down_inject", 8192, 260), M(s "_up", 256, 8192) }
  int l = -1;
  b->head = M("output", 2048, 248320);
  b->end = (q4hc){V("output_hc_norm", 8192), M("output_hc_down", 8192, 256), M("output_hc_up", 256, 8192)};
  l = 1;
  b->pk = M("ple_key", 2048, 8192);
  b->pv = M("ple_value", 2048, 2048);
  b->pkn = V("ple_norm_key", 8192);
  b->pqn = V("ple_norm_query", 8192);
  b->pcn = V("ple_norm_conv", 8192);
  b->pc = M("ple_conv1d", 4, 8192);
  /* Keep all mutable checkpoint data contiguous for one DMA per save.
   * The first 60 MiB hold the recurrent matrices in layer order. */
  const size_t recurrent = 30 * 32 * 128 * 128 * 4;
  b->state_bytes = recurrent + 30 * 4 * 8192 * 4 + (10 + b->mtp) * 2048 + 10 * 8192 * 4 + b->mtp * 32768;
  b->state = q4alloc(b, b->state_bytes);
  /* Attention partials and index scores have disjoint lifetimes. During
   * two-row verification only their first two rows are live, leaving
   * room for the recurrent undo image until the next commit or rollback. */
  size_t row = 16 * 32 * 258 * sizeof(float), score = b->stride * sizeof(float);
  size_t scratch = row * (b->T < 128 ? b->T : 128);
  if (scratch < score * 128)
    scratch = score * 128;
  size_t offset = 2 * (row > score ? row : score);
  if (b->mtp && scratch < offset + recurrent)
    scratch = offset + recurrent;
  b->tmp = q4alloc(b, scratch);
  b->scores = b->tmp;
  if (b->mtp)
    b->undo = (unsigned char *)b->tmp + offset;
  size_t off = 0, tail = recurrent;
  for (l = 0; l < 40 + (int)b->mtp; l++) {
    if (l == 40) {
      b->en = V("nextn.enorm", 2048);
      b->hn = V("nextn.hnorm", 8192);
      b->eh = M("nextn.eh_proj", 4096, 2048);
      b->mend =
          (q4hc){V("nextn.hc_head_norm", 8192), M("nextn.hc_head_down", 8192, 256), M("nextn.hc_head_up", 256, 8192)};
    }
    q4layer *v = b->l + l;
    v->att = HC("hc_attn");
    v->ff = HC("hc_ffn");
    v->router = M("ffn_gate_inp", 2048, 256);
    v->sg = V("ffn_gate_inp_shexp", 2048);
    v->eg = q4load(b, g, l, "ffn_gate_exps.weight", 2048, 512, 256);
    v->eu = q4load(b, g, l, "ffn_up_exps.weight", 2048, 512, 256);
    v->ed = q4load(b, g, l, "ffn_down_exps.weight", 512, 2048, 256);
    v->g = M("ffn_gate_shexp", 2048, 512);
    v->u = M("ffn_up_shexp", 2048, 512);
    v->d = M("ffn_down_shexp", 512, 2048);
    if (l < 40 && l % 4 != 3) {
      v->q = M("attn_qkv_gate", 2048, 12288);
      v->o = M("ssm_out", 4096, 2048);
      v->ba = M("ssm_beta_alpha", 2048, 64);
      v->a = q4load(b, g, l, "ssm_a", 32, 1, 1);
      v->bias = q4load(b, g, l, "ssm_dt.bias", 32, 1, 1);
      v->norm = V("ssm_norm", 128);
      v->conv = M("ssm_conv1d", 4, 8192);
      if (b->mtp)
        v->undo = b->undo + off;
      v->state = b->state + off;
      off += 32 * 128 * 128 * 4;
      v->hist = b->state + tail;
      tail += 4 * 8192 * 4;
    } else {
      v->q = M("attn_q", 2048, 8192);
      v->k = M("attn_k", 2048, 512);
      v->v = M("attn_v", 2048, 512);
      v->o = M("attn_output", 4096, 2048);
      v->qn = V("attn_q_norm", 256);
      v->kn = V("attn_k_norm", 256);
      v->iq = M("indexer.q_proj", 2048, 512);
      v->ik = M("indexer.k_proj", 2048, 128);
      v->iqn = V("indexer.q_norm", 128);
      v->ikn = V("indexer.k_norm", 128);
      v->kv = q4alloc(b, (size_t)b->hot * 576);
      if (b->hot < b->ctx)
        v->cold = q4alloc(b, ((b->ctx - b->hot + 4095) / 4096) * sizeof(void *));
      v->pool = q4alloc(b, ((b->stride + 4095) / 4096) * sizeof(void *));
      v->hist = b->state + tail;
      tail += 2048;
    }
    fprintf(stderr, "Qwen4 layer %d/%u, %.1f MiB allocated\n", l + 1, 40 + b->mtp, b->bytes / 1048576.);
  }
  b->phist = (float *)(b->state + tail);
  tail += 10 * 8192 * 4;
  if (b->mtp) {
    b->hidden = (float *)(b->state + tail);
    tail += 32768;
  }
  if (off != recurrent || tail != b->state_bytes)
    ie_die("Qwen4 checkpoint layout");
#undef HC
#undef V
#undef M
}
/* Rows are read from the mapped files only when their token occurs. */
static void q4embed(q4gpu *b, unsigned id, float *x) {
  if (id >= 248320)
    ie_die("Qwen4 token out of range");
  static const signed char nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
  const unsigned char *p = (const unsigned char *)b->embed->data + (size_t)id * 1152;
  for (int j = 0; j < 64; j++, p += 18) {
    float d = ie_f16_to_f32(*(const uint16_t *)p);
    for (int i = 0; i < 32; i++)
      x[j * 32 + i] = d * nl[p[2 + i % 16] >> (i / 16 * 4) & 15];
  }
}
typedef struct q4job {
  q4gpu *b;
  const unsigned *ids, *prev;
  float *dst;
  unsigned T, start, step;
} q4job;
static void *q4rows(void *arg) {
  q4job job = *(q4job *)arg;
  q4gpu *b = job.b;
  const unsigned *ids = job.ids, *prev = job.prev;
  float *dst = job.dst;
  unsigned T = job.T;
  for (unsigned t = job.start; t < T; t += job.step) {
    unsigned id = ids[t];
    if (id >= 248320)
      ie_die("Qwen4 token out of range");
    float *x = dst + 2048 * t, *y = dst + 2048 * T + 2048 * t;
    q4embed(b, id, x);
    uint64_t key = id * b->mul[0] ^ (uint64_t)prev[2 * t + 1] * b->mul[1];
    for (int h = 0; h < 16; h++) {
      if (h == 8)
        key ^= (uint64_t)prev[2 * t] * b->mul[2];
      uint64_t row = b->off[h] + key % b->size[h];
      const unsigned char *r = (const unsigned char *)b->table->data + row * 136;
      for (int j = 0; j < 4; j++, r += 34) {
        float d = ie_f16_to_f32(*(const uint16_t *)r);
        for (int i = 0; i < 32; i++)
          *y++ = d * ((const signed char *)r)[2 + i];
      }
    }
  }
  return NULL;
}
static void q4wait(sem_t *sem) {
  while (sem_wait(sem) != 0)
    if (errno != EINTR)
      ie_die("Qwen4 Engram worker wait failed");
}

static void *q4worker_loop(void *arg) {
  q4worker *w = arg;
  for (;;) {
    q4wait(&w->request);
    if (!w->job)
      return NULL;
    q4rows(w->job);
    sem_post(&w->done);
  }
}

static void q4worker_open(q4worker *w) {
  if (sem_init(&w->request, 0, 0) == 0) {
    if (sem_init(&w->done, 0, 0) == 0) {
      if (pthread_create(&w->thread, NULL, q4worker_loop, w) == 0) {
        w->started = 1;
        return;
      }
      sem_destroy(&w->done);
    }
    sem_destroy(&w->request);
  }
  fprintf(stderr, "Qwen4 Engram worker unavailable, using serial verification input\n");
}

static void q4worker_close(q4worker *w) {
  if (w->started) {
    w->job = NULL;
    sem_post(&w->request);
    pthread_join(w->thread, NULL);
    sem_destroy(&w->done);
    sem_destroy(&w->request);
    w->started = 0;
  }
}

static void q4prepare(q4gpu *b, const unsigned *ids, unsigned T, float *dst) {

  /* A boundary resets both hash inputs after that token. Keep per-token
   * history separately so a later boundary never changes an earlier row. */
  unsigned history[2048], a = b->prev[1], c = b->prev[0];
  for (unsigned t = 0; t < T; t++) {
    history[2 * t] = a;
    history[2 * t + 1] = c;
    a = ids[t] == 248044 ? 248044 : c;
    c = ids[t];
  }
  if (b->verify && T == 2 && b->row_worker.started) {
    q4job first = {b, ids, history, dst, T, 0, 2};
    q4job second = {b, ids, history, dst, T, 1, 2};
    /* The request publishes the job. Completion keeps its stack storage alive
     * until the worker has finished writing the independent second row. */
    b->row_worker.job = &second;
    sem_post(&b->row_worker.request);
    q4rows(&first);
    q4wait(&b->row_worker.done);
    return;
  }
  unsigned workers = T >= 32 ? 8 : 1;
  pthread_t threads[8];
  int active[8] = {0};
  q4job jobs[8];
  for (unsigned i = 0; i < workers; i++)
    jobs[i] = (q4job){b, ids, history, dst, T, i, workers};
  for (unsigned i = 1; i < workers; i++) {
    active[i] = pthread_create(threads + i, NULL, q4rows, jobs + i) == 0;
    if (!active[i])
      q4rows(jobs + i);
  }
  q4rows(jobs);
  for (unsigned i = 1; i < workers; i++)
    if (active[i])
      pthread_join(threads[i], NULL);
}
static void q4ahead(q4gpu *b) {
  unsigned n = b->base.next_count;
  if (!n || n > b->T)
    return;
  memcpy(b->ahead_ids, b->base.next_tokens, n * 4);
  memcpy(b->ahead_prev, b->prev, 8);
  q4prepare(b, b->ahead_ids, n, b->ahead);
  b->ahead_count = n;
}
static void q4input(q4gpu *b, const unsigned *ids, unsigned T) {
  if (b->ahead_count == T && !memcmp(ids, b->ahead_ids, T * 4) && !memcmp(b->prev, b->ahead_prev, 8)) {
    float *swap = b->input;
    b->input = b->ahead;
    b->ahead = swap;
  } else
    q4prepare(b, ids, T, b->input);
  b->ahead_count = 0;
  for (unsigned t = 0; t < T; t++) {
    unsigned id = ids[t];
    b->prev[1] = id == 248044 ? 248044 : b->prev[0];
    b->prev[0] = id;
  }
  HIP(H.Memcpy(b->emb, b->input, T * 2048 * 4, hipMemcpyHostToDevice));

  HIP(H.Memcpy(b->j, b->input + 2048 * T, T * 2048 * 4, hipMemcpyHostToDevice));
}
enum {
  QFN_qpack,
  QFN_mm,
  QFN_norm,
  QFN_low,
  QFN_mix,
  QFN_inject,
  QFN_pleg,
  QFN_conv,
  QFN_delta,
  QFN_delta23,
  QFN_dgate,
  QFN_router,
  QFN_sw,
  QFN_combine,
  QFN_qkv,
  QFN_indexq,
  QFN_tailkey,
  QFN_scores,
  QFN_scores_batch,
  QFN_select512,
  QFN_attend,
  QFN_attend_stable,
  QFN_finishatt,
  QFN_qkv_prefill,
  QFN_wide14,
  QFN_wide8,
  QFN_wide12,
  QFN_dense0,
  QFN_dense8,
  QFN_dense12,
  QFN_dense13,
  QFN_dense14,
  QFN_hc_up_mix28,
  QFN_dense30,
  QFN_dot0,
  QFN_dot8,
  QFN_dot12,
  QFN_dot13,
  QFN_dot14,
  QFN_dot23,
  QFN_dot30,
  QFN_clearwork,
  QFN_groupwork,
  QFN_group18,
  QFN_group21,
  QFN_group22,
  QFN_act18,
  QFN_gateup22,
  QFN_shift4,
  QFN_concat4,
  QFN_pair0,
  QFN_pair8,
  QFN_pair12,
  QFN_pair13,
  QFN_pair14,
  QFN_pair30,
  QFN_winners,
  QFN_ie_topk_part,
  QFN_ie_topk_merge,
  QFN_reset_stage,
  QFN_mark_stage,
  QFN_stage_kv,
  QFN_prepare_delta,
  QFN_conv_tail,
  QFN_iq18,
  QFN_iq21,
  QFN_iq22,
  QFN_expand4,
  QFN_shortlist,
  QFN_draft_head,
  QFN_narrow0,
  QFN_narrow8,
  QFN_narrow12,
  QFN_narrow13,
  QFN_narrow14,
  QFN_narrow30,
  QFN_shared_swiglu_q5
};
_Static_assert(QFN_shared_swiglu_q5 < 80, "Qwen4 kernel table capacity");
#define QCALL(name, nx, ny, nz, ...)                                                                                   \
  do {                                                                                                                 \
    hipFunction_t *fp = &b->fn[QFN_##name];                                                                            \
    if (!*fp)                                                                                                          \
      HIP(H.ModuleGetFunction(fp, b->mod, #name));                                                                     \
    void *args_[] = {__VA_ARGS__};                                                                                     \
    HIP(H.ModuleLaunchKernel(                                                                                          \
        *fp, nx, ny, nz,                                                                                               \
        (QFN_##name >= QFN_dense0 && QFN_##name <= QFN_dense30                                                         \
             ? 128                                                                                                     \
             : (QFN_##name >= QFN_group18 && QFN_##name <= QFN_gateup22 ? 128                                           \
                                                                       : (QFN_##name >= QFN_narrow0 ? 32 : 256))),     \
        1, 1, 0, b->stream, args_, NULL));                                                                             \
  } while (0)
static void q4mm(q4gpu *b, q4mat w, float *x, float *y, unsigned T, unsigned mode) {
  /* Long output projections share the 128 x 128 tile with recurrent QKV. */
  if (!mode && T >= 1008 && w.n == 4096 && w.m == 2048) {
    if (w.t == 14 && w.bytes == 3360) {
      QCALL(wide14, 16, (T + 127) / 128, 1, &w.p, &x, &y, &T);
      return;
    }
    if (w.t == 8 && w.bytes == 4352) {
      QCALL(wide8, 16, (T + 127) / 128, 1, &w.p, &x, &y, &T);
      return;
    }
    if (w.t == 12 && w.bytes == 2304 && T >= 4032) {
      QCALL(wide12, 16, (T + 127) / 128, 1, &w.p, &x, &y, &T);
      return;
    }
  }
  if (!mode && T == 2) {
#define PAIR(t)                                                                                                        \
  case t:                                                                                                              \
    QCALL(pair##t, (w.m + 7) / 8, 1, 1, &w.p, &x, &y, &w.n, &w.m, &w.bytes);                                           \
    return
    switch (w.t) {
      PAIR(0);
      PAIR(8);
      PAIR(12);
      PAIR(13);
      PAIR(14);
      PAIR(30);
    }
#undef PAIR
  }
  if (!mode && T >= 4 && w.m <= 512) {
#define NARROW(t)                                                                                                      \
  case t:                                                                                                              \
    QCALL(narrow##t, (w.m + 15) / 16, (T + 15) / 16, 1, &w.p, &x, &y, &w.n, &w.m, &w.bytes, &T);                       \
    return
    switch (w.t) {
      NARROW(0);
      NARROW(8);
      NARROW(12);
      NARROW(13);
      NARROW(14);
      NARROW(30);
    }
#undef NARROW
  }
  if (!mode && T >= 4)
    switch (w.t) {
    case 0:
      QCALL(dense0, (w.m + 63) / 64, (T + 63) / 64, 1, &w.p, &x, &y, &w.n, &w.m, &w.bytes, &T);
      return;
    case 8:
      QCALL(dense8, (w.m + 63) / 64, (T + 63) / 64, 1, &w.p, &x, &y, &w.n, &w.m, &w.bytes, &T);
      return;
    case 12:
      QCALL(dense12, (w.m + 63) / 64, (T + 63) / 64, 1, &w.p, &x, &y, &w.n, &w.m, &w.bytes, &T);
      return;
    case 13:
      QCALL(dense13, (w.m + 63) / 64, (T + 63) / 64, 1, &w.p, &x, &y, &w.n, &w.m, &w.bytes, &T);
      return;
    case 14:
      QCALL(dense14, (w.m + 63) / 64, (T + 63) / 64, 1, &w.p, &x, &y, &w.n, &w.m, &w.bytes, &T);
      return;
    case 30:
      QCALL(dense30, (w.m + 63) / 64, (T + 63) / 64, 1, &w.p, &x, &y, &w.n, &w.m, &w.bytes, &T);
      return;
    }
  switch (w.t) {
  case 0:
    QCALL(dot0, (w.m + 7) / 8, T, mode ? 8 : 1, &w.p, &x, &y, &b->ids, &w.n, &w.m, &w.bytes, &mode);
    return;
  case 8:
    QCALL(dot8, (w.m + 7) / 8, T, mode ? 8 : 1, &w.p, &x, &y, &b->ids, &w.n, &w.m, &w.bytes, &mode);
    return;
  case 12:
    QCALL(dot12, (w.m + 7) / 8, T, mode ? 8 : 1, &w.p, &x, &y, &b->ids, &w.n, &w.m, &w.bytes, &mode);
    return;
  case 13:
    QCALL(dot13, (w.m + 7) / 8, T, mode ? 8 : 1, &w.p, &x, &y, &b->ids, &w.n, &w.m, &w.bytes, &mode);
    return;
  case 14:
    QCALL(dot14, (w.m + 7) / 8, T, mode ? 8 : 1, &w.p, &x, &y, &b->ids, &w.n, &w.m, &w.bytes, &mode);
    return;
  case 23:
    QCALL(dot23, (w.m + 7) / 8, T, mode ? 8 : 1, &w.p, &x, &y, &b->ids, &w.n, &w.m, &w.bytes, &mode);
    return;
  case 30:
    QCALL(dot30, (w.m + 7) / 8, T, mode ? 8 : 1, &w.p, &x, &y, &b->ids, &w.n, &w.m, &w.bytes, &mode);
    return;
  }
  if (mode != 3 && (w.t == 18 || w.t == 21 || w.t == 22))
    QCALL(qpack, (w.n + 255) / 256, T * (mode == 2 ? 8 : 1), 1, &x, &b->quant, &w.n);
  if (mode && T >= 32) {
#define GROUP(t)                                                                                                       \
  case t:                                                                                                              \
    QCALL(group##t, (w.m + 63) / 64, 256 + (T + 1) / 2, 1, &w.p, &b->quant, &y, &b->worklist, &w.n, &w.m, &w.bytes,    \
          &mode);                                                                                                      \
    return
    switch (w.t) {
      GROUP(18);
      GROUP(21);
      GROUP(22);
    }
#undef GROUP
  }
  if (mode) {
#define IQ(t)                                                                                                          \
  case t:                                                                                                              \
    QCALL(iq##t, w.m / 8, T, 8, &w.p, &b->quant, &y, &b->ids, &w.n, &w.m, &w.bytes, &mode);                            \
    return
    switch (w.t) {
      IQ(18);
      IQ(21);
      IQ(22);
    }
#undef IQ
  }
  QCALL(mm, (w.m + 7) / 8, T, mode ? 8 : 1, &w.p, &x, &b->quant, &y, &b->ids, &w.t, &w.n, &w.m, &w.bytes, &mode);
}
#define MM(w, x, y) q4mm(b, w, x, y, T, 0)
static void q4norm(q4gpu *b, float *x, q4mat w, float *y, unsigned T) {
  unsigned n = 2048, h = 4;
  QCALL(norm, h, T, 1, &x, &w.p, &y, &n, &h);
}
static void q4mix(q4gpu *b, q4hc hc, unsigned T, unsigned last) {
  q4norm(b, b->x, hc.norm, b->norm, T);
  MM(hc.down, b->norm, b->a);
  QCALL(low, 1, T, 1, &b->a, &b->low, &b->inj, &last);
  if (!last && !b->verify && (T == 1008 || T == 1024) && hc.up.t == 14 &&
      hc.up.n == 256 && hc.up.m == 8192 && hc.up.bytes == 210) {
    QCALL(hc_up_mix28, 128, (T + 63) / 64, 1, &hc.up.p, &b->low, &b->norm, &b->in, &T);
  } else {
    MM(hc.up, b->low, b->up);
    QCALL(mix, 8, T, 1, &b->norm, &b->up, &b->in);
  }
}
static void q4blocks(q4gpu *b, int first, int limit, unsigned pos, unsigned T, int replay, unsigned warm) {
  unsigned one = 1, zero = 0;
  for (int l = first; l < limit; l++) {
    q4layer *v = b->l + l;
    if (l == 1) {
      MM(b->pk, b->j, b->a);
      MM(b->pv, b->j, b->c);
      q4norm(b, b->a, b->pkn, b->d, T);
      q4norm(b, b->x, b->pqn, b->e, T);
      QCALL(pleg, 1, T, 1, &b->d, &b->e, &b->c, &b->a);
      q4norm(b, b->a, b->pcn, b->d, T);
      QCALL(conv, 32, T >= 16 ? T : 1, 1, &b->d, &b->phist, &b->pc.p, &b->a, &b->x, &T, &b->position, &one);
      if (T >= 16)
        QCALL(conv_tail, 32, 10, 1, &b->d, &b->phist, &T, &b->position, &one);
    }
    q4mix(b, v->att, T, 0);
    if (!warm) {
      /* Wide tiles reuse the Q4_K weights across a near-full prefill chunk. */
      if (l < 40 && l % 4 != 3 && T >= 1008 && v->q.t == 12 && v->q.n == 2048 &&
          v->q.m == 12288 && v->q.bytes == 1152) {
        QCALL(qkv_prefill, 96, (T + 127) / 128, 1, &v->q.p, &b->in, &b->a, &T);
      } else {
        MM(v->q, b->in, b->a);
      }
    }
    if (l < 40 && l % 4 != 3) {
      MM(v->ba, b->in, b->c);
      QCALL(conv, 32, T >= 16 ? T : 1, 1, &b->a, &v->hist, &v->conv.p, &b->d, &b->x, &T, &b->position, &zero);
      if (T >= 16)
        QCALL(conv_tail, 32, 4, 1, &b->a, &v->hist, &T, &b->position, &zero);
      QCALL(prepare_delta, 4, T, 1, &b->d, &b->c, &v->a.p, &v->bias.p, &b->f);
      /* Pipeline successive timesteps on full prefill chunks. */
      if (T >= 1008 && !b->verify)
        QCALL(delta23, 128, 1, 1, &b->d, &b->c, &b->f, &v->state, &b->e, &T, &v->undo, &b->verify);
      else
        QCALL(delta, 128, 1, 1, &b->d, &b->c, &b->f, &v->state, &b->e, &T, &v->undo, &b->verify);
      QCALL(dgate, 4, T, 1, &b->e, &v->norm.p, &b->a);
    } else {
      MM(v->k, b->in, b->c);
      MM(v->v, b->in, b->d);
      QCALL(qkv, 3, T, 1, &b->a, &b->c, &b->d, &v->qn.p, &v->kn.p, &b->f, &v->kv, &v->cold, &b->hot, &b->freq,
            &b->position, &warm);
      if (!warm)
        MM(v->iq, b->in, b->c);
      MM(v->ik, b->in, b->d);
      QCALL(indexq, 1, T, 1, &b->c, &b->d, &v->iqn.p, &v->ikn.p, &b->freq, &v->hist, &v->pool, &b->position, &warm);
      QCALL(tailkey, 1, 1, 1, &b->d, &v->hist, &b->position, &T);
      /* Warming the draft needs only keys, values and index history. */
      if (warm)
        continue;
      if (pos + T > 2048) {
        for (unsigned offset = 0; offset < T; offset += 128) {
          unsigned count = T - offset < 128 ? T - offset : 128;
          float *query = b->c + 512 * offset;
          unsigned *ids = (unsigned *)b->sel + 512 * offset;
          if (count >= 4) {
            unsigned keys = (pos + offset + count) / 4;
            QCALL(scores_batch, (keys + 31) / 32, (count + 3) / 4, 1, &query, &v->pool, &b->scores, &b->stride,
                  &b->position, &offset, &count);
          } else {
            QCALL(scores, ((replay ? b->stride : (pos + offset + count) / 4) + 7) / 8, count, 1, &query, &v->pool,
                  &b->scores, &b->stride, &b->position, &offset);
          }
          QCALL(select512, 1, count, 1, &b->scores, &ids, &b->stride, &b->position, &offset);
        }
      }
      if (b->hot < b->ctx && (pos + T > b->hot || (replay && pos + T > 2048))) {
        QCALL(reset_stage, (b->stride + 255) / 256, 1, 1, &b->map, &b->list, &b->stride, &b->position, &T, &b->hot);
        QCALL(mark_stage, 1, T, 1, &b->sel, &b->map, &b->list, &b->position, &b->hot);
        QCALL(stage_kv, T * 513 < 8192 ? T * 513 : 8192, 1, 1, &v->cold, &b->stage, &b->map, &b->list, &b->position, &T,
              &b->hot);
      }
      for (unsigned offset = 0; offset < T; offset += 128) {
        unsigned count = T - offset < 128 ? T - offset : 128;
        float *query = b->f + 4096 * offset, *gate = b->a + 8192 * offset, *dest = b->e + 4096 * offset;
        unsigned *ids = (unsigned *)b->sel + 512 * offset;
        if (count == 128) {
          QCALL(attend_stable, 4, count, 4, &query, &v->kv, &v->cold, &b->hot, &b->stage, &b->map, &ids, &b->tmp, &b->position,
                &offset);
        } else {
          QCALL(attend, 4, count, 4, &query, &v->kv, &v->cold, &b->hot, &b->stage, &b->map, &ids, &b->tmp, &b->position,
                &offset);
        }
        QCALL(finishatt, 16, count, 1, &b->tmp, &gate, &dest);
      }
    }
    MM(v->o, b->e, b->c);
    QCALL(inject, 32, T, 1, &b->x, &b->c, &b->inj);
    q4mix(b, v->ff, T, 0);
    MM(v->router, b->in, b->a);
    QCALL(router, 1, T, 1, &b->a, &b->in, &v->sg.p, &b->ids, &b->g, &b->h);
    /* Long shared Q5_K projections use the same input tile and FP32 SwiGLU. */
    if (l < 40 && T >= 1008 && v->g.t == 13 && v->u.t == 13 &&
        v->g.n == 2048 && v->g.m == 512 && v->u.n == 2048 && v->u.m == 512 &&
        v->g.bytes == 1408 && v->u.bytes == 1408) {
      QCALL(shared_swiglu_q5, 32, (T + 15) / 16, 1, &v->g.p, &v->u.p, &b->in, &b->c, &T);
    } else {
      MM(v->g, b->in, b->c);
      MM(v->u, b->in, b->d);
      QCALL(sw, 2, T, 1, &b->c, &b->d);
    }
    MM(v->d, b->c, b->e);
    if (T >= 32) {
      QCALL(clearwork, 1, 1, 1, &b->worklist);
      QCALL(groupwork, 256, 1, 1, &b->ids, &b->worklist, &T);
    }
    const int paired_projection = T >= 1008 && v->eg.t == v->eu.t && (v->eg.t == 18 || v->eg.t == 22);
    if (paired_projection) {
      QCALL(qpack, (v->eg.n + 255) / 256, T, 1, &b->in, &b->quant, &v->eg.n);
      unsigned tiles = 256 + (T + 1) / 2;
      if (v->eg.t == 18) {
        QCALL(act18, (v->eg.m + 63) / 64, tiles, 1, &v->eg.p, &v->eu.p, &b->quant, &b->c, &b->d,
              &b->worklist, &v->eg.n, &v->eg.m, &v->eg.bytes);
      } else {
        QCALL(gateup22, (v->eg.m + 63) / 64, tiles, 1, &v->eg.p, &v->eu.p, &b->quant, &b->c, &b->d,
              &b->worklist, &v->eg.n, &v->eg.m, &v->eg.bytes);
      }
    } else {
      q4mm(b, v->eg, b->in, b->c, T, 1);
      q4mm(b, v->eu, b->in, b->d, T, (v->eg.t == 18 || v->eg.t == 21 || v->eg.t == 22) ? 3 : 1);
    }
    if (!paired_projection || v->eg.t != 18)
      QCALL(sw, 2, T * 8, 1, &b->c, &b->d);
    q4mm(b, v->ed, b->c, b->a, T, 2);
    QCALL(combine, 8, T, 1, &b->e, &b->a, &b->h, &b->g);
    QCALL(inject, 32, T, 1, &b->x, &b->e, &b->inj);
  }
}
static void q4reduce(q4gpu *b, float *v, unsigned rows, unsigned *map, unsigned n) {
  unsigned zero = 0, one = 1;
  QCALL(winners, 256, rows, 1, &v, &b->scratch, &b->best, &zero, &map, &n);
  QCALL(winners, 1, rows, 1, &v, &b->scratch, &b->best, &one, &map, &n);
}
static unsigned q4winner(q4gpu *b, unsigned row) {
  unsigned id;
  HIP(H.Memcpy(&id, b->best + row, 4, hipMemcpyDeviceToHost));
  if (id >= 248320)
    ie_die("Qwen4 nonfinite logit");
  return id;
}
static void q4remember(q4gpu *b, unsigned row) {
  HIP(H.Memcpy(b->hidden, b->x + 8192 * row, 32768, hipMemcpyDeviceToDevice));
}
/* Populate the draft KV from real target residuals. Only the proposal
 * needs a vocabulary projection. Its logits never reach the sampler. */
static unsigned q4draft(q4gpu *b, float *embedding, unsigned pos, unsigned T, int predict) {
  HIP(H.Memcpy(b->position, &pos, 4, hipMemcpyHostToDevice));
  HIP(H.Memcpy(b->emb, embedding, T * 8192, hipMemcpyHostToDevice));
  int replay = b->graphs && T == 1;
  /* After consecutive misses use the full draft vocabulary until a hit.
   * The target always projects all rows and owns the sampling decision. */
  unsigned limited = predict && b->short_mode && b->misses < 2;
  unsigned gi = limited ? 9 + 2 * b->selected + (pos >= 2048) : 4 + 2 * predict + (pos >= 2048);
  if (replay && b->graph_exec[gi])
    goto launch_draft;
  if (replay)
    HIP(H.StreamBeginCapture(b->stream, 2));
  QCALL(shift4, 32, T, 1, &b->hidden, &b->x, &b->d, &b->emb, &b->c);
  q4norm(b, b->d, b->hn, b->norm, T);
  unsigned n = 2048, h = 1;
  QCALL(norm, 1, T, 1, &b->c, &b->en.p, &b->e, &n, &h);
  QCALL(concat4, 64, T, 1, &b->e, &b->norm, &b->a);
  float *target = b->x;
  b->x = b->mx;
  q4mm(b, b->eh, b->a, b->x, 4 * T, 0);
  q4blocks(b, 40, 41, pos, T, replay, !predict);
  if (predict) {
    q4mix(b, b->mend, 1, 1);
    if (limited) {
      float *last = b->logits + b->selected * 248320;
      QCALL(shortlist, 153, 1, 1, &last, &b->short_map);
      QCALL(draft_head, 6624, 1, 1, &b->head.p, &b->in, &b->draft_logits, &b->short_map, &b->head.bytes);
      q4reduce(b, b->draft_logits, 1, b->short_map, 52992);
    } else {
      q4mm(b, b->head, b->in, b->draft_logits, 1, 0);
      q4reduce(b, b->draft_logits, 1, NULL, 248320);
    }
  }
  b->x = target;
  if (replay) {
    void *graph = NULL;
    HIP(H.StreamEndCapture(b->stream, &graph));
    HIP(H.GraphInstantiate(&b->graph_exec[gi], graph, NULL, NULL, 0));
    HIP(H.GraphDestroy(graph));
  launch_draft:
    HIP(H.GraphLaunch(b->graph_exec[gi], b->stream));
  }
  HIP(H.StreamSynchronize(b->stream));
  if (!predict)
    return 0;
  return q4winner(b, 0);
}
/* One tentative token fits in the unused oldest entry of each history
 * ring. Pooled keys are consumed only after their four tokens are final.
 * Only the recurrent matrices need an explicit undo image. */
static void q4rollback(q4gpu *b) {
  if (!b->pending)
    return;
  HIP(H.Memcpy(b->state, b->undo, 30 * 32 * 128 * 128 * 4, hipMemcpyDeviceToDevice));
  memcpy(b->prev, b->prior, sizeof b->prev);
  b->pos--;
  b->pending = 0;
}
/* Append mapped 4096-token pages only as the sequence grows. The
 * device page tables stay at fixed addresses across graph replays. */
static void q4reserve(q4gpu *b, unsigned end) {
  /* Device-resident FP16 index pages grow with the conversation. The
   * table address is stable for graph replay and prefix restoration. */
  while (end > b->index_pages * 16384) {
    for (unsigned i = 0; i < 40 + b->mtp; i++)
      if (b->l[i].kv) {
        void *page = q4alloc(b, 4096 * 256);
        HIP(H.Memcpy((void **)b->l[i].pool + b->index_pages, &page, sizeof page, hipMemcpyHostToDevice));
      }
    b->index_pages++;
  }
  const size_t layer_bytes = 4096 * 576;
  while (end > b->hot + 4096 * b->pages) {
    void *page;
    HIP(H.HostMalloc(&page, layer_bytes * (10 + b->mtp), 0));
    b->pinned[b->npin++] = page;
    unsigned h = 0;
    for (unsigned i = 0; i < 40 + b->mtp; i++)
      if (b->l[i].kv) {
        void *slice = (unsigned char *)page + layer_bytes * h++;
        HIP(H.Memcpy((void **)b->l[i].cold + b->pages, &slice, sizeof slice, hipMemcpyHostToDevice));
      }
    b->pages++;
  }
}
static void q4run(backend *base, int sec, const uint32_t *tokens, uint32_t T, uint32_t pos, int last, uint32_t *out,
                  float *prob) {
  q4gpu *b = (q4gpu *)base;
  q4rollback(b);
  (void)last;
  if (sec || prob || !T || T > b->T || pos > b->ctx - T || (pos && pos != b->pos))
    ie_die("Qwen4 requires contiguous text input within context");
  if (!pos) {
    HIP(H.Memset(b->state, 0, b->state_bytes));
    b->prev[0] = b->prev[1] = 248044;
  }
  q4reserve(b, pos + T);
  if (!b->verify)
    b->misses = 0;
  q4input(b, tokens, T);
  QCALL(expand4, 32, T, 1, &b->emb, &b->x);
  HIP(H.Memcpy(b->position, &pos, 4, hipMemcpyHostToDevice));
  /* One graph for the dense prefix, one for sparse attention. The current
   * position lives on device so replay never reuses a captured offset. */
  if (b->graphs && !out && T == b->T && pos + T <= 2048) {
    if (!b->graph_exec[8]) {
      void *graph = NULL;
      HIP(H.StreamBeginCapture(b->stream, 2));
      q4blocks(b, 0, 40, pos, T, 0, 0);
      HIP(H.StreamEndCapture(b->stream, &graph));
      HIP(H.GraphInstantiate(&b->graph_exec[8], graph, NULL, NULL, 0));
      HIP(H.GraphDestroy(graph));
    }
    HIP(H.GraphLaunch(b->graph_exec[8], b->stream));
    q4ahead(b);
    HIP(H.StreamSynchronize(b->stream));
    b->pos = pos + T;
    if (b->mtp) {
      q4draft(b, b->input, pos, T, 0);
      q4remember(b, T - 1);
    }
    return;
  }
  const int replay = b->graphs && (T == 1 || b->verify) && out;
  const int sparse = (pos + T > 2048) + 2 * b->verify;
  if (replay && b->graph_exec[sparse])
    goto launch;
  if (replay)
    HIP(H.StreamBeginCapture(b->stream, 2));
  q4blocks(b, 0, 40, pos, T, replay, 0);
  q4ahead(b);
  b->pos = pos + T;
  if (T > 1 && (pos + T) / 2048 != pos / 2048)
    fprintf(stderr, "Qwen4 prefill %u\n", pos + T);
  if (!out) {
    HIP(H.DeviceSynchronize());
    if (b->mtp) {
      q4draft(b, b->input, pos, T, 0);
      q4remember(b, T - 1);
    }
    return;
  }
  float *save = b->x;
  unsigned rows = b->verify ? 2 : 1;
  b->x += 8192 * (T - rows);
  q4mix(b, b->end, rows, 1);
  b->x = save;
  q4mm(b, b->head, b->in, b->logits, rows, 0);
  q4reduce(b, b->logits, rows, NULL, 248320);
  if (replay) {
    void *graph = NULL;
    HIP(H.StreamEndCapture(b->stream, &graph));
    HIP(H.GraphInstantiate(&b->graph_exec[sparse], graph, NULL, NULL, 0));
    HIP(H.GraphDestroy(graph));
  launch:
    b->pos = pos + T;
    HIP(H.GraphLaunch(b->graph_exec[sparse], b->stream));
  }
  if (b->stream)
    HIP(H.StreamSynchronize(b->stream));
  b->selected = 0;
  out[T - 1] = q4winner(b, 0);
  if (b->verify) {
    b->other = q4winner(b, 1);
    q4remember(b, 0);
  } else if (b->mtp) {
    q4draft(b, b->input, pos, T, 0);
    q4remember(b, T - 1);
  }
}
static int q4topk(backend *base, int id, uint32_t row, uint32_t n, uint32_t nv, uint32_t k, float *val, uint32_t *idx) {
  (void)id;
  (void)row;
  if (n != 1 || nv != 248320 || !k || k > 64)
    return 0;
  q4gpu *b = (q4gpu *)base;
  unsigned cs = 4096, ng = (nv + cs - 1) / cs, nc = ng * k;
  float *v = b->logits + b->selected * nv;
  QCALL(ie_topk_part, ng, 1, 1, &v, &nv, &nv, &k, &cs, &ng, &b->cv, &b->ci);
  QCALL(ie_topk_merge, 1, 1, 1, &b->cv, &b->ci, &nc, &k, &b->ov, &b->oi);
  HIP(H.StreamSynchronize(b->stream));
  HIP(H.Memcpy(val, b->ov, k * 4, hipMemcpyDeviceToHost));
  HIP(H.Memcpy(idx, b->oi, k * 4, hipMemcpyDeviceToHost));
  return 1;
}
static void q4read(backend *base, int id, uint32_t row, uint32_t n, float *dst) {
  (void)id;
  (void)row;
  if (n != 1)
    ie_die("Qwen4 only keeps final logits");
  q4gpu *b = (q4gpu *)base;
  HIP(H.Memcpy(dst, b->logits + b->selected * 248320, 248320 * 4, hipMemcpyDeviceToHost));
}
static uint32_t q4step(backend *base, uint32_t tok, uint32_t pos, float *logits, double *ms) {
  double start = ds_now_ms();
  unsigned out;
  q4gpu *b = (q4gpu *)base;
  if (b->pending && pos + 1 == b->pos && tok == b->proposal) {
    b->hits++;
    b->misses = 0;
    b->pending = 0;
    q4draft(b, b->input + 2048, pos, 1, 0);
    q4remember(b, 1);
    b->selected = 1;
    out = b->other;
  } else {
    if (b->pending)
      b->misses++;
    q4rollback(b);
    if (b->mtp && pos && pos == b->pos && pos + 1 < b->ctx) {
      q4reserve(b, pos + 2);
      q4embed(b, tok, b->input);
      b->proposal = q4draft(b, b->input, pos, 1, 1);
      b->prior[0] = tok;
      b->prior[1] = tok == 248044 ? 248044 : b->prev[0];
      unsigned ids[2] = {tok, b->proposal}, got[2];
      b->verify = 1;
      q4run(base, 0, ids, 2, pos, 1, got, NULL);
      b->verify = 0;
      out = got[1];
      b->pending = 1;
      b->tried++;
    } else
      q4run(base, 0, &tok, 1, pos, 1, &out, NULL);
  }
  if (logits)
    q4read(base, 0, 0, 1, logits);
  if (ms)
    *ms = ds_now_ms() - start;
  return out;
}
static void q4accept(backend *base, uint32_t k) {
  (void)base;
  (void)k;
}
/* The append-only K/V and pooled index are already valid up to the
 * restored position. Save the recurrent state, short convolution rings,
 * unfinished index group and the two preceding Engram token IDs. */
static void q4snap(backend *base, int save, int slot, int hbuf, uint32_t pos) {
  (void)hbuf;
  q4gpu *b = (q4gpu *)base;
  if (slot < 0 || slot >= 4)
    ie_die("Qwen4 snapshot slot");
  q4rollback(b);
  if (b->mtp && save && b->tried)
    fprintf(stderr, "Qwen4 MTP accepted %u/%u cumulative\n", b->hits, b->tried);
  const size_t n = b->state_bytes;
  if (save) {
    if (b->pos != pos)
      ie_die("Qwen4 checkpoint position mismatch");
    if (!b->snap[slot])
      b->snap[slot] = malloc(n);
    if (!b->snap[slot])
      ie_die("Qwen4 checkpoint allocation");
    b->saved[slot][0] = pos;
    memcpy(b->saved[slot] + 1, b->prev, sizeof b->prev);
  } else {
    if (!b->snap[slot] || b->saved[slot][0] != pos)
      ie_die("Qwen4 invalid checkpoint");
    b->pos = pos;
    memcpy(b->prev, b->saved[slot] + 1, sizeof b->prev);
  }
  if (save)
    HIP(H.Memcpy(b->snap[slot], b->state, n, hipMemcpyDeviceToHost));
  else
    HIP(H.Memcpy(b->state, b->snap[slot], n, hipMemcpyHostToDevice));
}
static void q4close(backend *base) {
  q4gpu *b = (q4gpu *)base;
  q4worker_close(&b->row_worker);
  for (int i = 0; i < 13; i++)
    if (b->graph_exec[i])
      HIP(H.GraphExecDestroy(b->graph_exec[i]));
  for (unsigned i = 0; i < b->count; i++)
    HIP(H.Free(b->alloc[i]));
  for (int i = 0; i < 4; i++)
    free(b->snap[i]);
  if (b->hosthead)
    HIP(H.HostFree(b->hosthead));
  if (b->stream && H.StreamDestroy)
    HIP(H.StreamDestroy(b->stream));
  HIP(H.ModuleUnload(b->mod));
  gguf_close(&b->ple);
  for (unsigned i = 0; i < b->npin; i++)
    HIP(H.HostFree(b->pinned[i]));
  free(b->ahead);
  free(b->input);
  free(b);
}
backend *qwen4_open(gguf_file *g, graph *gr, unsigned ctx, unsigned T, const char *hsaco, unsigned draft) {
  if (!ctx || ctx > 1048576 || !T || T > ctx || T > 1024)
    ie_die("Qwen4 requires --chunk 1..1024 and a valid context");
  hip_load();
  HIP(H.Init(0));
  HIP(H.SetDevice(0));
  q4gpu *b = calloc(1, sizeof *b);
  if (!b)
    ie_die("Qwen4 allocation");
  HIP(H.ModuleLoad(&b->mod, hsaco));
  b->ctx = ctx;
  b->hot = ctx;
  if (getenv("IE_Q4_HOT_KV")) {
    unsigned hot = atoi(getenv("IE_Q4_HOT_KV"));
    if (hot >= 2048 && hot < ctx)
      b->hot = hot & ~3u;
  }
  fprintf(stderr, "Qwen4 KV GPU prefix %u, host tail %u tokens\n", b->hot, ctx - b->hot);
  b->T = T;
  b->stride = (ctx + 3) / 4;
  b->base.snap = q4snap;
  b->base.step = q4step;
  b->base.run = q4run;
  b->base.accept = q4accept;
  b->base.read_rows = q4read;
  b->base.topk = q4topk;
  b->base.close = q4close;
  gr->kv_len = calloc(10, sizeof(unsigned));
  if (!gr->kv_len)
    ie_die("Qwen4 KV metadata allocation");
  for (int i = 0; i < 10; i++)
    gr->kv_len[i] = ctx;
  gr->n_ctx = ctx;
  gr->T = T;
  gr->df_cap = gr->ds_feat = gr->df_feat = gr->h_out = gr->mtp_h = gr->mtp_g = -1;
  gr->n_bufs = 1;
  gr->logits = 0;
  gr->bufs = calloc(1, sizeof(buf));
  if (!gr->bufs)
    ie_die("Qwen4 logits metadata allocation");
  gr->bufs[0].stride = 248320 * 4;
  gr->bufs[0].rows = 1;
  b->mtp = draft;
  if (b->mtp && T < 2)
    ie_die("MTP requires chunk >= 2");
  q4weights(b, g);
  b->short_mode =
      b->mtp && b->head.t == 13 && getenv("IE_Q4_DRAFT_SHORTLIST") && atoi(getenv("IE_Q4_DRAFT_SHORTLIST")) == 1;
  if (b->short_mode)
    b->short_map = q4alloc(b, 52992 * 4);
#define BUF(name, n) b->name = q4alloc(b, (size_t)T * (n) * 4)
  if (b->mtp) {
    BUF(mx, 8192);
  }
  BUF(x, 8192);

  BUF(low, 256);
  BUF(inj, 4);

  /* The embedding is consumed before the first HC up projection. */

  BUF(in, 2048);
  BUF(a, 16384);
  BUF(c, 4096);
  BUF(d, 8192);
  BUF(e, 8192);
  /* HC normalization can run in place on d. The embedding and HC up
   * projection are consumed before the layer writes the attention result. */
  b->norm = b->d;
  b->up = b->e;
  b->emb = b->e;
  BUF(f, 4096);
  BUF(g, 8);
  BUF(h, 1);
  BUF(j, 2048);

  BUF(quant, 1280);
  BUF(ids, 8);
  b->worklist = q4alloc(b, (1 + 18 * (256 + (T + 1) / 2)) * 4);

  BUF(sel, 512);
#undef BUF
  b->logits = q4alloc(b, 248320 * 4 * (1 + b->mtp));

  b->freq = q4alloc(b, 128);
  b->position = q4alloc(b, 4);
  if (b->hot < ctx) {
    b->stage = q4alloc(b, 8192 * 2304);
    b->map = q4alloc(b, b->stride * 4);
    b->list = q4alloc(b, 8193 * 4);
  }
  b->cv = q4alloc(b, 16384);
  b->ci = q4alloc(b, 16384);
  b->ov = q4alloc(b, 256);
  b->oi = q4alloc(b, 256);
  b->best = q4alloc(b, 8);
  b->scratch = q4alloc(b, 2048);
  if (b->mtp)
    b->draft_logits = q4alloc(b, 248320 * 4);
  const char *graphs = getenv("IE_Q4_GRAPH");
  b->graphs = graphs && graphs[0] == '1';
  if (b->graphs)
    HIP(H.StreamCreate(&b->stream));
  float freq[32];
  for (int i = 0; i < 32; i++)
    freq[i] = powf(1e7f, -i / 32.f);
  HIP(H.Memcpy(b->freq, freq, 128, hipMemcpyHostToDevice));
  b->ahead = malloc(T * 4096 * 4);
  if (!b->ahead)
    ie_die("Qwen4 staging allocation");
  b->input = malloc(T * 4096 * 4);
  if (!b->input)
    ie_die("Qwen4 host allocation");
  fprintf(stderr, "Qwen4 native gfx1201: %.1f MiB device allocations, context %u, chunk %u, mapped Q8 Engram\n",
          b->bytes / 1048576., ctx, T);
  if (b->mtp)
    q4worker_open(&b->row_worker);
  return &b->base;
}
#undef MM
#undef QCALL
