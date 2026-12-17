"""Launch a counter marker on the CUDA stream under test."""

import ctypes as C


PTX = b"""
.version 8.0
.target sm_90
.address_size 64

.visible .entry stamp(.param .u64 destination) {
    .reg .u32 sm;
    .reg .u64 address, ticks, nanos;
    ld.param.u64 address, [destination];
    mov.u32 sm, %smid;
    mov.u64 ticks, %clock64;
    mov.u64 nanos, %globaltimer;
    st.global.u64 [address], ticks;
    st.global.u64 [address+8], nanos;
    cvt.u64.u32 ticks, sm;
    st.global.u64 [address+16], ticks;
    ret;
}
"""


class Clock:
    def __init__(self, ordinal=0):
        self.lib = C.CDLL("libcuda.so.1")
        self.call("cuInit", 0)
        device = C.c_int()
        self.call("cuDeviceGet", C.byref(device), ordinal)
        self.pci_bus = C.create_string_buffer(32)
        self.call("cuDeviceGetPCIBusId", self.pci_bus, len(self.pci_bus), device)
        self.module = C.c_void_p()
        self.function = C.c_void_p()
        self.call("cuModuleLoadData", C.byref(self.module), PTX)
        self.call("cuModuleGetFunction", C.byref(self.function), self.module, b"stamp")

    def call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            message = C.c_char_p()
            self.lib.cuGetErrorName(status, C.byref(message))
            raise RuntimeError(f"{name} returned {status}: {message.value!r}")

    def stamp(self, pointer, stream):
        destination = C.c_uint64(pointer)
        parameters = (C.c_void_p * 1)(C.addressof(destination))
        self.call("cuLaunchKernel", self.function, 1, 1, 1, 1, 1, 1, 0,
                  C.c_void_p(stream), parameters, None)
