#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
using U = unsigned;
using L = unsigned long long;
using D = double3;
constexpr int N = 64 * 2650, H = 524288, T = 256;
#define K int i = blockIdx.x * blockDim.x + threadIdx.x
#define OK(x)                                                                  \
  do {                                                                         \
    auto e = (x);                                                              \
    if (e != cudaSuccess) {                                                    \
      fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(e));             \
      return int(e);                                                           \
    }                                                                          \
  } while (0)
struct Cell {
  D center, normal, eigen, plane;
  double cov[6], confidence, angle;
  L edges;
  int key, start, n, inliers, best, ground, region, parent;
};
struct Pool {
  float3 xyz[N];
  int2 pix[N];
  int seq[N], a[N], b[N], keys[N], keys2[N], idx[N], ord[N], code[N],
      beg[N + 1], nc;
  int sorted[N], sizes[N], table[H], tile[T * T], rejection[6], error;
  U raw[N * 15];
  Cell cells[N];
  float net[N], score[N], height[N], logit[N];
  unsigned char mask[N];
  char temp[16 << 20];
};
__device__ D sub(D a, D b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ D add(D a, D b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ D divv(D a, double b) { return {a.x / b, a.y / b, a.z / b}; }
__device__ double dot(D a, D b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ D pt(Pool *p, int j) {
  float3 x = p->xyz[j];
  return {x.x, x.y, x.z};
}
__device__ D local(Pool *p, int s, int j) {
  return sub(pt(p, p->ord[s + j]), pt(p, p->ord[s]));
}
__device__ int tile(double x, double y) {
  return (int(floor(x * .5)) + 128) * T + int(floor(y * .5)) + 128;
}
__global__ void pack(Pool *p, int n, float *f) {
  K;
  if (i >= n)
    return;
  float3 x = p->xyz[i];
  int a = floorf(x.x * 2), b = floorf(x.y * 2), c = floorf(x.z * 2);
  if (abs(a) > 500 || abs(b) > 500 || abs(c) > 500) {
    p->error = 1;
    return;
  }
  p->code[i] = ((a + 512) * 1024 + b + 512) * 1024 + c + 512;
  p->seq[i] = p->a[i] = i;
  if (f) {
    int2 t = p->pix[i];
    int j = t.x * 2650 + t.y;
    f[j] = x.x / 75.f;
    f[N + j] = x.y / 75.f;
    f[2 * N + j] = x.z / 75.f;
    f[3 * N + j] = 1.f;
  }
}
__global__ void keys(Pool *p, int n, int axis, int *id) {
  K;
  if (i >= n)
    return;
  int j = id[i];
  float3 v = p->xyz[j];
  int x = __float_as_int(axis == 2 ? v.z : axis == 1 ? v.y : v.x);
  p->keys[i] = axis < 0 ? p->code[j] : x ^ ((x >> 31) & 0x7fffffff);
}
__global__ void flags(Pool *p, int n) {
  K;
  if (i < n)
    p->keys[i] = !i || p->keys2[i] != p->keys2[i - 1];
}
__global__ void starts(Pool *p, int n) {
  K;
  if (i >= n)
    return;
  int j = p->idx[i] - 1;
  if (p->keys[i])
    p->beg[j] = i;
  if (i == n - 1) {
    p->beg[j + 1] = n;
    p->nc = j + 1;
  }
}
__device__ bool lessxyz(float3 a, float3 b, int i, int j) {
  return a.x != b.x   ? a.x < b.x
         : a.y != b.y ? a.y < b.y
         : a.z != b.z ? a.z < b.z
                      : i < j;
}
__global__ void group(Pool *p, int n, int *id, bool rank) {
  K;
  if (i >= n)
    return;
  int j = p->idx[i] - 1, s = p->beg[j], end = p->beg[j + 1], m = end - s,
      k = id[i], r = 0;
  if (rank)
    for (int t = s; t < end; t++)
      r += lessxyz(p->xyz[id[t]], p->xyz[k], id[t], k);
  p->ord[rank ? s + r : i] = k;
  if (i < p->nc) {
    int l = p->beg[i], size = p->beg[i + 1] - l;
    Cell &c = p->cells[i];
    c.key = p->keys2[l];
    c.n = size;
    c.start = l;
    c.parent = i;
    c.region = c.ground = c.inliers = 0;
    c.edges = 0;
    c.confidence = 0;
    c.best = -1;
    p->keys[i] = size >= 7 ? size : 0x7fffffff;
  } else
    p->keys[i] = 0x7fffffff;
}
__device__ int lower(int *a, int n, int v) {
  int l = 0;
  while (l < n) {
    int m = (l + n) / 2;
    if (a[m] < v)
      l = m + 1;
    else
      n = m;
  }
  return l;
}
// PCG64 raw stream is fixed by seed, voxel populations determine the draw
// bounds.
__global__ void layout(Pool *p, int n) {
  K;
  if (i >= n)
    return;
  int m = p->sizes[i];
  if (m == 0x7fffffff)
    return;
  int first = lower(p->sizes, n, m), end = lower(p->sizes, n, m + 1);
  int batch = max(1, 300000 / (m * 32)),
      s = first + ((i - first) / batch) * batch;
  int j = p->sorted[i];
  p->a[j] = 96 * s + 32 * (i - s);
  p->b[j] = 32 * min(batch, end - s);
}
__device__ int sample(Pool *p, int pos, int m) {
  int shift = 0;
  while (shift < 5 && pos >= p->rejection[shift])
    shift++;
  return __umulhi(p->raw[pos + shift], U(m));
}
__global__ void rejects(Pool *p, int n, int pass) {
  K;
  if (i >= n || p->sizes[i] == 0x7fffffff)
    return;
  if (pass && p->rejection[pass - 1] > N * 15)
    return;
  int j = p->sorted[i], m = p->sizes[i];
  for (int d = 0; d < 3; d++) {
    U bound = m - d, threshold = (-bound) % bound;
    for (int t = 0; t < 32; t++) {
      int a = p->a[j] + d * p->b[j] + t;
      if ((!pass || a >= p->rejection[pass - 1]) &&
          p->raw[a + pass] * bound < threshold) {
        atomicMin(p->rejection + pass, a);
        if (pass == 5)
          p->error = 2;
      }
    }
  }
}
__device__ int3 triple(Pool *p, int j, int m, int t) {
  if (m <= 6) {
    for (int x = 0; x < m - 2; x++)
      for (int y = x + 1; y < m - 1; y++)
        for (int z = y + 1; z < m; z++)
          if (t-- == 0)
            return {x, y, z};
    return {0, 0, 0};
  }
  int pos = p->a[j] + t, stride = p->b[j];
  int a = sample(p, pos, m), b = sample(p, pos + stride, m - 1),
      c = sample(p, pos + 2 * stride, m - 2);
  b += b >= a;
  c += c >= min(a, b);
  c += c >= max(a, b);
  return {a, b, c};
}
template <class V> __device__ V minus3(V a, V b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
template <class V> __device__ V cast3(D a) {
  using F = decltype(a.x);
  V b;
  b.x = a.x;
  b.y = a.y;
  b.z = a.z;
  return b;
}
template <class V> __device__ auto dp(V a, V b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
template <class V> __global__ void fit(Pool *p) {
  K;
  int j = i / 32, t = i % 32;
  if (j >= p->nc)
    return;
  Cell &c = p->cells[j];
  int m = c.n, s = c.start;
  if (m < 3)
    return;
  auto q = triple(p, j, m, t);
  V o = cast3<V>(local(p, s, q.x)), a = minus3(cast3<V>(local(p, s, q.y)), o),
    b = minus3(cast3<V>(local(p, s, q.z)), o);
  V v = {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
  auto len = sqrt(dp(v, v));
  bool valid = len > 1e-10 * sqrt(dp(a, a)) * sqrt(dp(b, b));
  int count = 0;
  if (valid) {
    v.x /= len;
    v.y /= len;
    v.z /= len;
    auto d = dp(v, o);
    for (int k = 0; k < m; k++)
      count += fabs(dp(v, cast3<V>(local(p, s, k))) - d) < 0.1;
  }
  int result = count * 32 + 31 - t;
  for (int z = 16; z; z /= 2)
    result = max(result, __shfl_xor_sync(0xffffffff, result, z));
  if (t == 31 - result % 32) {
    c.best = t;
    c.inliers = result / 32;
    c.plane = {v.x, v.y, v.z};
  }
}
__device__ void eigen(double a[3][3], D &vals, D &normal) {
  double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int it = 0; it < 8; it++) {
    if (fabs(a[0][1]) + fabs(a[0][2]) + fabs(a[1][2]) < 1e-30)
      break;
    for (int k = 0; k < 3; k++) {
      int i = k == 2 ? 1 : 0, j = k == 0 ? 1 : 2;
      double b = a[i][j];
      if (fabs(b) < 1e-30)
        continue;
      double tau = (a[j][j] - a[i][i]) / (2 * b),
             t = copysign(1., tau) / (fabs(tau) + sqrt(1 + tau * tau)),
             c = 1 / sqrt(1 + t * t), s = t * c;
      a[i][i] -= t * b;
      a[j][j] += t * b;
      a[i][j] = a[j][i] = 0;
      for (int l = 0; l < 3; l++) {
        if (l != i && l != j) {
          double x = a[l][i], y = a[l][j];
          a[i][l] = a[l][i] = c * x - s * y;
          a[j][l] = a[l][j] = s * x + c * y;
        }
        double x = v[l][i], y = v[l][j];
        v[l][i] = c * x - s * y;
        v[l][j] = s * x + c * y;
      }
    }
  }
  int x = 0, y = 1, z = 2;
  if (a[x][x] > a[y][y]) {
    x = 1;
    y = 0;
  }
  if (a[y][y] > a[z][z]) {
    int h = y;
    y = z;
    z = h;
  }
  if (a[x][x] > a[y][y]) {
    int h = x;
    x = y;
    y = h;
  }
  vals = {fmax(0., a[x][x]), fmax(0., a[y][y]), fmax(0., a[z][z])};
  D w = {v[0][x], v[1][x], v[2][x]};
  normal = (w.z < 0 || (w.z == 0 && (w.y < 0 || (w.y == 0 && w.x < 0))))
               ? divv(w, -1.)
               : w;
}

__device__ int hashpos(int key) { return (U(key) * 2654435761u) >> (32 - 19); }
__device__ double projection(Cell &c, int tileid) {
  return c.center.z +
         ((tileid / T - 128) * 2 + 1 - c.center.x) *
             (-c.normal.x / c.normal.z) +
         ((tileid % T - 128) * 2 + 1 - c.center.y) * (-c.normal.y / c.normal.z);
}
__global__ void pca(Pool *p) {
  K;
  if (i >= p->nc)
    return;
  Cell &c = p->cells[i];
  int m = c.n, n = c.inliers, s = c.start;
  if (n < 3)
    return;
  D v = c.plane;
  double d = dot(v, local(p, s, triple(p, i, m, c.best).x));
  D mean = {0, 0, 0};
  int cnt = 0;
  for (int k = 0; k < m; k++) {
    D a = local(p, s, k);
    if (fabs(dot(v, a) - d) < .1) {
      mean = add(mean, a);
      cnt++;
    }
  }
  if (cnt < 3) {
    c.inliers = 0;
    return;
  }
  n = c.inliers = cnt;
  mean = divv(mean, n);
  c.center = add(mean, pt(p, p->ord[s]));
  double a[3][3] = {};
  for (int k = 0; k < m; k++) {
    D x = local(p, s, k);
    if (fabs(dot(v, x) - d) >= .1)
      continue;
    D q = sub(x, mean);
    double b[3] = {q.x, q.y, q.z};
    for (int l = 0; l < 3; l++)
      for (int h = l; h < 3; h++)
        a[l][h] += b[l] * b[h];
  }
  int h = 0;
  for (int l = 0; l < 3; l++)
    for (int j = l; j < 3; j++)
      c.cov[h++] = a[j][l] = a[l][j] = a[l][j] / (n - 1);
  eigen(a, c.eigen, c.normal);
  D e = c.eigen;
  if (!(e.y > 1e-12 * e.z)) {
    c.inliers = 0;
    return;
  }
  c.angle = acos(fmin(1., fmax(0., c.normal.z))) * 57.29577951308232;
  double f = double(n) / m;
  c.confidence = f * ((e.y - e.x) / e.z) * fmin(1., (n - 2) / 6.);
  if (c.angle >= 10)
    return;
  c.ground = 1;
  int pos = hashpos(c.key);
  while (atomicCAS(p->table + pos, -1, i) != -1)
    pos = (pos + 1) & (H - 1);
}
__global__ void anchors(Pool *p) {
  K;
  if (i >= p->nc)
    return;
  Cell &c = p->cells[i];
  if (!c.ground || c.inliers < 6 || double(c.inliers) / c.n < .7 ||
      c.confidence < .05)
    return;
  int u = tile(c.center.x, c.center.y), old = atomicCAS(p->tile + u, -1, i);
  double z = projection(c, u);
  while (old != -1) {
    double cur = projection(p->cells[old], u);
    if (cur < z || (cur == z && old <= i))
      break;
    int j = atomicCAS(p->tile + u, old, i);
    if (j == old)
      break;
    old = j;
  }
}
__device__ int findcell(Pool *p, int key) {
  int pos = hashpos(key);
  for (;;) {
    int j = p->table[pos];
    if (j < 0 || p->cells[j].key == key)
      return j;
    pos = (pos + 1) & (H - 1);
  }
}
__device__ int neighbor(int key, int t) {
  return key + ((t / 25 - 2) * 1024 + t / 5 % 5 - 2) * 1024 + t % 5 - 2;
}
__global__ void edges(Pool *p) {
  K;
  int j = i / 32, t = i % 32;
  if (j >= p->nc || !p->cells[j].ground)
    return;
  int key = p->cells[j].key;
  U a = __ballot_sync(0xffffffff, findcell(p, neighbor(key, t)) >= 0);
  U b = __ballot_sync(0xffffffff,
                      t < 30 && findcell(p, neighbor(key, t + 32)) >= 0);
  if (!t)
    p->cells[j].edges = L(a) | (L(b) << 32);
}
__device__ int root(Pool *p, int j) {
  int h;
  while ((h = atomicAdd(&p->cells[j].parent, 0)) != j) {
    int k = atomicAdd(&p->cells[h].parent, 0);
    if (k != h)
      atomicCAS(&p->cells[j].parent, h, k);
    j = k;
  }
  return j;
}
__global__ void join(Pool *p) {
  K;
  if (i >= p->nc)
    return;
  Cell &c = p->cells[i];
  for (L mask = c.edges; mask; mask &= mask - 1) {
    int j = findcell(p, neighbor(c.key, __ffsll(mask) - 1));
    int a = root(p, i), b = root(p, j);
    while (a != b) {
      int x = max(a, b), y = min(a, b);
      if (atomicCAS(&p->cells[x].parent, x, y) == x)
        break;
      a = root(p, x);
      b = root(p, y);
    }
  }
}
__global__ void countregion(Pool *p) {
  K;
  if (i < p->nc && p->cells[i].ground)
    atomicAdd(&p->cells[root(p, i)].region, 1);
}
__device__ float clip(float x) { return fminf(1.f, fmaxf(x, 0.f)); }
__global__ void evidence(Pool *p, int n) {
  K;
  if (i >= n)
    return;
  int k = p->ord[i], j = p->idx[i] - 1;
  Cell &c = p->cells[j];
  D x = pt(p, k);
  int u = tile(x.x, x.y), num = 0;
  double z[8];
  for (int l = 0; l < 9; l++)
    if (l != 4) {
      int id = p->tile[u + (l / 3 - 1) * T + l % 3 - 1];
      if (id < 0)
        continue;
      Cell &r = p->cells[id];
      D a = sub(x, r.center);
      double y =
          r.center.z - (a.x * r.normal.x + a.y * r.normal.y) / r.normal.z;
      int h = num++;
      while (h > 0 && z[h - 1] > y) {
        z[h] = z[h - 1];
        h--;
      }
      z[h] = y;
    }
  float dh = num >= 3 ? x.z - z[(num - 1) / 4] : NAN;
  p->height[k] = dh;
  float score = 0;
  if (c.inliers >= 3) {
    float tilt = clip((float(c.angle) - 10.f) / 35.f);
    float dist =
        clip((float(fabs(dot(sub(x, c.center), c.normal))) - .10f) / .30f);
    float dep = num >= 3 ? clip((fabsf(dh) - .15f) / .60f) : 0.f;
    int sz = c.ground ? p->cells[root(p, j)].region : 0;
    float support =
        num >= 3 ? clip(log1pf(sz) / logf(33.f)) * (1.f - dep) : 0.f;
    score =
        float(c.confidence) * (.25f * ((1.f - tilt) * (1.f - dist)) * support -
                               fmaxf(fmaxf(tilt, dist), dep));
  }
  p->score[k] = score;
  p->mask[k] = c.ground;
}
__global__ void fuse(Pool *p, int n, float *y) {
  K;
  if (i >= n)
    return;
  int2 q = p->pix[i];
  p->net[i] = y[q.x * 2650 + q.y];
  float x = p->net[i] + 4.f * p->score[i];
  p->logit[i] = x;
  p->mask[i] = x >= 0;
}
struct State {
  Pool *p;
  cudaEvent_t e[16];
};
extern "C" int init(State **st, U *raw) {
  State *s = new State;
  *st = s;
  OK(cudaMalloc(&s->p, sizeof(Pool)));
  OK(cudaMemset(&s->p->error, 0, 4));
  OK(cudaMemcpy(s->p->raw, raw, N * 15 * 4, cudaMemcpyHostToDevice));
  for (auto &ev : s->e)
    OK(cudaEventCreate(&ev));
  return 0;
}
extern "C" size_t bytes() { return sizeof(Pool); }
extern "C" int upload(State *s, cudaStream_t q, int n, float3 *x, int2 *z,
                      float *f, int profile) {
  Pool *p = s->p;
  if (profile)
    OK(cudaEventRecord(s->e[0], q));
  OK(cudaMemcpyAsync(p->xyz, x, 12 * n, cudaMemcpyHostToDevice, q));
  if (f) {
    OK(cudaMemcpyAsync(p->pix, z, 8 * n, cudaMemcpyHostToDevice, q));
    OK(cudaMemsetAsync(f, 0, N * 16, q));
  }
  if (profile)
    OK(cudaEventRecord(s->e[1], q));
  pack<<<(n + 255) / 256, 256, 0, q>>>(p, n, f);
  OK(cudaEventRecord(s->e[2], q));
  return cudaGetLastError();
}
#define MARK(i)                                                                \
  if (profile)                                                                 \
  OK(cudaEventRecord(s->e[i], q))
extern "C" int geometry(State *s, cudaStream_t q, int n, int mode,
                        int profile) {
  Pool *p = s->p;
  int g = (n + 255) / 256;
  size_t space = sizeof(p->temp);
  int *id = p->a, *out = p->b;
  OK(cudaMemsetAsync(p->table, 255, sizeof(p->table), q));
  OK(cudaMemsetAsync(p->tile, 255, sizeof(p->tile), q));
  OK(cudaMemsetAsync(p->rejection, 127, sizeof(p->rejection), q));
  for (int axis = (mode & 1) ? -1 : 2; axis >= -1; axis--) {
    keys<<<g, 256, 0, q>>>(p, n, axis, id);
    space = sizeof(p->temp);
    OK(cub::DeviceRadixSort::SortPairs(p->temp, space, p->keys, p->keys2, id,
                                       out, n, 0, axis < 0 ? 30 : 32, q));
    int *t = id;
    id = out;
    out = t;
  }
  flags<<<g, 256, 0, q>>>(p, n);
  space = sizeof(p->temp);
  OK(cub::DeviceScan::InclusiveSum(p->temp, space, p->keys, p->idx, n, q));
  starts<<<g, 256, 0, q>>>(p, n);
  group<<<g, 256, 0, q>>>(p, n, id, mode & 1);
  space = sizeof(p->temp);
  OK(cub::DeviceRadixSort::SortPairs(p->temp, space, p->keys, p->sizes, p->seq,
                                     p->sorted, n, 0, 31, q));
  layout<<<g, 256, 0, q>>>(p, n);
  MARK(3);
  for (int a = 0; a < 6; a++)
    rejects<<<g, 256, 0, q>>>(p, n, a);
  if (mode & 2)
    fit<float3><<<(n + 3) / 4, 128, 0, q>>>(p);
  else
    fit<D><<<(n + 3) / 4, 128, 0, q>>>(p);
  MARK(4);
  pca<<<g, 256, 0, q>>>(p);
  MARK(5);
  anchors<<<g, 256, 0, q>>>(p);
  edges<<<(n + 3) / 4, 128, 0, q>>>(p);
  MARK(6);
  join<<<g, 256, 0, q>>>(p);
  countregion<<<g, 256, 0, q>>>(p);
  MARK(7);
  evidence<<<g, 256, 0, q>>>(p, n);
  MARK(8);
  return cudaGetLastError();
}
extern "C" int finish(State *s, cudaStream_t q, int n, float *y, void *host,
                      int profile) {
  Pool *p = s->p;
  MARK(9);
  if (y)
    fuse<<<(n + 255) / 256, 256, 0, q>>>(p, n, y);
  MARK(10);
  OK(cudaMemcpyAsync(host, p->mask, n, cudaMemcpyDeviceToHost, q));
  OK(cudaMemcpyAsync((char *)host + N, &p->error, 4, cudaMemcpyDeviceToHost,
                     q));
  MARK(11);
  return cudaGetLastError();
}
extern "C" int linkq(State *s, cudaStream_t q, int i, int record) {
  if (record) {
    OK(cudaEventRecord(s->e[i], q));
  } else
    OK(cudaStreamWaitEvent(q, s->e[i]));
  return 0;
}
extern "C" int timings(State *s, float *t) {
  for (int i = 0; i < 11; i++)
    OK(cudaEventElapsedTime(t + i, s->e[i], s->e[i + 1]));
  OK(cudaEventElapsedTime(t + 11, s->e[12], s->e[13]));
  return 0;
}
extern "C" int debug(State *s, int n, int *idx, int *ord, Cell *c, float *score,
                     float *height, float *logit, float *net, int *nc) {
  auto p = s->p;
#define COPY(a, b, l) OK(cudaMemcpy(a, p->b, l, cudaMemcpyDeviceToHost))
  COPY(idx, idx, n * 4);
  COPY(ord, ord, n * 4);
  COPY(score, score, n * 4);
  COPY(height, height, n * 4);
  COPY(logit, logit, n * 4);
  COPY(net, net, n * 4);
  OK(cudaMemcpy(nc, &p->nc, 4, cudaMemcpyDeviceToHost));
  COPY(c, cells, *nc * sizeof(Cell));
  return 0;
}
