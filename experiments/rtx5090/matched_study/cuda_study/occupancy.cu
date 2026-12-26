// Theoretical resident blocks, independent of Nsight access.
#include "voxel.cu"
template <class Kernel>
int report(const char *name, Kernel f, int threads, int maximum) {
  cudaFuncAttributes a;
  int blocks;
  OK(cudaFuncGetAttributes(&a, f));
  OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, threads, 0));
  printf("%s,%d,%d,%zu,%zu,%d,%d,%.4f\n", name, threads, a.numRegs,
         a.localSizeBytes, a.sharedSizeBytes, blocks, maximum,
         100.0 * threads * blocks / maximum);
  return 0;
}
int main() {
  cudaDeviceProp p;
  OK(cudaGetDeviceProperties(&p, 0));
  puts("kernel,threads,registers,local_bytes,shared_bytes,resident_blocks,max_"
       "threads_sm,theoretical_pct");
#define Q(f, t)                                                                \
  if (report(#f, f, t, p.maxThreadsPerMultiProcessor))                         \
  return 1
  Q(pack, 256);
  Q(group, 256);
  Q(layout, 256);
  Q(rejects, 256);
  Q(fit<D>, 128);
  Q(pca, 256);
  Q(anchors, 256);
  Q(edges, 128);
  Q(join, 256);
  Q(countregion, 256);
  Q(evidence, 256);
  Q(fuse, 256);
  return 0;
}
