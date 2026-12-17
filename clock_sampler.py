"""Bounded one-thread SM clock sampler for active CUDA work."""

import ctypes as C

import torch


SAMPLER_PTX = b"""
.version 8.0
.target sm_90
.address_size 64

.visible .entry sample_sm_clock(
    .param .u64 output,
    .param .u64 control,
    .param .u32 capacity,
    .param .u32 delay_ns
) {
    .reg .pred done;
    .reg .u32 limit, delay, index, stop, sm;
    .reg .u64 dst, flag, ticks, nanos;

    ld.param.u64 dst, [output];
    ld.param.u64 flag, [control];
    ld.param.u32 limit, [capacity];
    ld.param.u32 delay, [delay_ns];
    mov.u32 index, 0;
    mov.u32 sm, %smid;
again:
    ld.acquire.gpu.global.u32 stop, [flag];
    setp.ne.u32 done, stop, 0;
    @done bra finish;
    mov.u64 ticks, %clock64;
    mov.u64 nanos, %globaltimer;
    st.global.u64 [dst], nanos;
    st.global.u64 [dst+8], ticks;
    add.u64 dst, dst, 16;
    add.u32 index, index, 1;
    setp.ge.u32 done, index, limit;
    @done bra finish;
    nanosleep.u32 delay;
    bra again;
finish:
    st.global.u32 [flag+4], index;
    st.global.u32 [flag+8], sm;
    ret;
}

.visible .entry stop_sm_clock(.param .u64 control) {
    .reg .u64 address;
    .reg .u32 one;
    ld.param.u64 address, [control];
    mov.u32 one, 1;
    st.release.gpu.global.u32 [address], one;
    ret;
}
"""


class ClockSampler:
    def __init__(self, clock, *, delay_ns=16000, capacity=16384):
        self.clock = clock
        self.delay_ns = delay_ns
        self.capacity = capacity
        self.module = C.c_void_p()
        clock.call("cuModuleLoadData", C.byref(self.module), SAMPLER_PTX)
        self.sample = self.function(b"sample_sm_clock")
        self.stop = self.function(b"stop_sm_clock")
        self.stream = torch.cuda.Stream(priority=-1)
        self.reset = torch.cuda.Event()
        self.control = torch.empty(3, device="cuda", dtype=torch.int32)
        self.output = torch.empty((capacity, 2), device="cuda", dtype=torch.int64)
        self.host_control = torch.empty_like(self.control, device="cpu", pin_memory=True)
        self.host_output = torch.empty_like(self.output, device="cpu", pin_memory=True)

    def function(self, name):
        handle = C.c_void_p()
        self.clock.call("cuModuleGetFunction", C.byref(handle), self.module, name)
        return handle

    def launch(self, function, stream, *args):
        parameters = (C.c_void_p * len(args))(*(C.addressof(x) for x in args))
        self.clock.call("cuLaunchKernel", function, 1, 1, 1, 1, 1, 1, 0,
                        C.c_void_p(stream.cuda_stream), parameters, None)

    def measure(self, replay, queue):
        control = C.c_uint64(self.control.data_ptr())
        with torch.cuda.stream(replay.stream):
            self.control.zero_()
            self.reset.record()
        self.stream.wait_event(self.reset)
        self.launch(self.sample, self.stream, C.c_uint64(self.output.data_ptr()), control,
                    C.c_uint32(self.capacity), C.c_uint32(self.delay_ns))
        try:
            result = replay.measure(queue)
        finally:
            self.launch(self.stop, replay.stream, control)
            with torch.cuda.stream(self.stream):
                self.host_control.copy_(self.control, non_blocking=True)
                self.host_output.copy_(self.output, non_blocking=True)
                self.stream.synchronize()
            replay.stream.synchronize()
        _, count, sm = self.host_control.tolist()
        if count == self.capacity:
            raise RuntimeError("Clock sampler reached its bounded sample capacity before graph completion")
        return result, sm, self.host_output[:count].tolist()


def clock_window(samples, begin, end):
    """Integrate local clock samples over their overlap with an active window."""
    width = end - begin
    covered = 0
    cycles = 0
    used = []
    for (t0, c0), (t1, c1) in zip(samples, samples[1:]):
        overlap = min(end, t1) - max(begin, t0)
        if overlap <= 0 or c1 <= c0:
            continue
        covered += overlap
        cycles += (c1 - c0) * overlap / (t1 - t0)
        used.append(t1 - t0)
    return {
        "clock_mhz": 1000 * cycles / covered if covered else None,
        "coverage": covered / width if width > 0 else None,
        "sample_intervals_ns": used,
    }
