import Metal
guard let d = MTLCreateSystemDefaultDevice() else { print("NO METAL DEVICE"); exit(0) }
print("name:", d.name, "| unified memory:", d.hasUnifiedMemory, "| low power:", d.isLowPower)
print("recommended working set MB:", d.recommendedMaxWorkingSetSize >> 20, "| largest buffer MB:", d.maxBufferLength >> 20)
print("threadgroup memory:", d.maxThreadgroupMemoryLength, "| threads per group:", d.maxThreadsPerThreadgroup)
for (n, f) in [("apple5", MTLGPUFamily.apple5), ("apple6", .apple6), ("apple7", .apple7), ("apple8", .apple8), ("apple9", .apple9), ("mac2", .mac2), ("metal3", .metal3)] {
    print("family", n, d.supportsFamily(f))
}
