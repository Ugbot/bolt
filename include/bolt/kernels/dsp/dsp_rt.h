// bolt/kernels/dsp/dsp_rt.h — marks a kernel entry point as realtime (MAXX-65).
//
// BOLT_DSP_NONBLOCKING goes after `noexcept` on a function an audio thread may call. Under clang 20 or
// later built with -fsanitize=realtime, any malloc, lock or blocking syscall inside such a function
// aborts; everywhere else it is documentation. Debug assert() is the one thing in them that is not
// nonblocking (it reports before it aborts), so headers that use the mark put BOLT_DSP_RT_BEGIN /
// BOLT_DSP_RT_END around their code: that silences clang's static check, -Wfunction-effects, there.

#pragma once

#if defined(__clang__) && defined(__has_cpp_attribute)
#if __has_cpp_attribute(clang::nonblocking)
#define BOLT_DSP_NONBLOCKING [[clang::nonblocking]]
#define BOLT_DSP_RT_BEGIN \
    _Pragma("clang diagnostic push") _Pragma("clang diagnostic ignored \"-Wfunction-effects\"")
#define BOLT_DSP_RT_END _Pragma("clang diagnostic pop")
#endif
#endif
#ifndef BOLT_DSP_NONBLOCKING
#define BOLT_DSP_NONBLOCKING
#define BOLT_DSP_RT_BEGIN
#define BOLT_DSP_RT_END
#endif
