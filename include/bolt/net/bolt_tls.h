// bolt/net/bolt_tls.h — minimal OpenSSL 3.x TLS 1.3 client wrapper.
//
// Scope: client-side only. TLS 1.3 only (no 1.2 fallback). PODs only.
// All OpenSSL types live behind `void*` so callers can't poke at them —
// keeps this header free of any OpenSSL include.
//
// Tiger Style:
//   - No exceptions, no RTTI, no smart pointers.
//   - Bounded fields (fixed char arrays for paths / SNI).
//   - Two-phase init: caller stack-allocates TlsSocket, calls connect.
//   - Errors signalled via bool / negative return — no throws.
//
// Build-time toggle:
//   - When `BOLT_WITH_TLS` is undefined (no OpenSSL at configure time),
//     the .cpp ships stub bodies that return failure so consumers still
//     link.
#pragma once

#include "bolt/net/bolt_net_limits.h"
#include <cstdint>

namespace bolt::net {

// Caller-owned configuration. Plain POD; copy/move freely.
//
// `server_name`         — required for client SNI + cert hostname check;
//                         null-terminated, ≤255 chars.
// `ca_path`             — PEM file or hashed-dir of trust roots; empty
//                         string ("") = fall back to OpenSSL's default
//                         system trust store (`SSL_CTX_set_default_verify_paths`),
//                         plus the RHEL / SUSE root bundle when that store has no
//                         file and SSL_CERT_FILE / SSL_CERT_DIR are unset.
// `client_cert_path` /
// `client_key_path`     — mTLS client cert + private key (PEM). Both
//                         empty = no client cert.
// `verify_peer`         — true (default) → SSL_VERIFY_PEER + cert+hostname
//                         check. Set false ONLY for diagnostics.
// `insecure_skip_verify`— honoured only when verify_peer = false; lets
//                         the handshake proceed against self-signed certs.
// `handshake_timeout_ms`— wall-clock deadline for the connect+handshake
//                         loop. 0 = library default (5000 ms).
// `recv_timeout_ms`     — how long tls_send_all / tls_recv_all /
//                         tls_recv_some wait without progress (a throttled
//                         Kafka broker holds a response for seconds). 0 = the
//                         library default (5000 ms). The *_timeout APIs below
//                         take an explicit per-call bound instead.
struct TlsConfig {
    char           server_name[256];
    char           ca_path[512];
    char           client_cert_path[512];
    char           client_key_path[512];
    bool           verify_peer;
    bool           insecure_skip_verify;
    std::uint16_t  handshake_timeout_ms;
    std::uint16_t  recv_timeout_ms;
    // Fields below default to zero, which keeps the behaviour above.
    // allow_tls12          — accept TLS 1.2 as the floor (database servers:
    //                        MySQL, PostgreSQL < 12 builds). false = 1.3 only.
    // skip_hostname_check  — verify the chain but not the name (PG verify-ca,
    //                        MySQL VERIFY_CA). Ignored unless verify_peer.
    // *_pem / *_pem_len    — PEM bytes in memory, used instead of the path
    //                        twin when non-null. Read during connect only.
    bool           allow_tls12;
    bool           skip_hostname_check;
    std::uint8_t   _pad0[2];
    std::uint32_t  ca_pem_len;
    const char*    ca_pem;
    const char*    cert_pem;
    const char*    key_pem;
    std::uint32_t  cert_pem_len;
    std::uint32_t  key_pem_len;
};

// Live connection handle. Owned by caller; pass by pointer to all funcs.
// `ssl_ctx` / `ssl` are opaque (`SSL_CTX*` / `SSL*` internally).
// `fd` is the underlying TCP socket (SOCKET on Windows, int on POSIX —
// stored as int either way; cast at the call site in the .cpp).
// `handshake_done` flips to true after a successful tls_client_connect.
constexpr std::uint32_t k_tls_error_max = 192u;

struct TlsSocket {
    void*  ssl_ctx;
    void*  ssl;
    int    fd;
    bool   handshake_done;
    // Wait without progress tls_send_all / tls_recv_all / tls_recv_some allow,
    // from TlsConfig::recv_timeout_ms; 0 = the library default (5000 ms).
    std::uint16_t recv_timeout_ms;
    // Why the last connect/start failed: verify result, OpenSSL reason,
    // timeout. Empty on success. Never holds key material.
    char   error[k_tls_error_max];
};

// Connect a fresh TCP socket to (ipv4, port), then drive an OpenSSL 3.x
// TLS 1.3 handshake on it. `ipv4` is in host byte order.
// Returns true iff the handshake completes and (when verify_peer is set)
// the peer cert + hostname check pass.
// On failure, any partially-opened resources are torn down before return.
bool tls_client_connect(TlsSocket*       out,
                        const TlsConfig* cfg,
                        std::uint32_t    ipv4,
                        std::uint16_t    port) noexcept;

// Upgrade an already connected TCP socket to TLS (PostgreSQL SSLRequest,
// MySQL CLIENT_SSL, SMTP/LDAP STARTTLS). The socket is switched to
// non-blocking. On success `out` owns `fd` and tls_close closes it. On
// failure `fd` stays the caller's (still open) and out->error says why.
bool tls_client_start(TlsSocket*       out,
                      const TlsConfig* cfg,
                      int              fd) noexcept;

// Decrypted bytes already buffered inside the session. A readiness wait on
// the socket must not block while this is non-zero.
std::uint32_t tls_pending(const TlsSocket* s) noexcept;

// Write `len` bytes. Returns `len` on success, -1 on error.
// Uses the library's default per-call deadline; cfg is not retained by socket.
std::int64_t tls_send_all(const TlsSocket* s,
                          const void*      data,
                          std::uint32_t    len) noexcept;

// Read exactly `len` bytes. Returns true on full read, false on EOF /
// error / timeout.
bool tls_recv_all(const TlsSocket* s,
                  void*            data,
                  std::uint32_t    len) noexcept;

// Read up to `cap` bytes. Returns bytes read (>=0), or -1 on error.
// 0 means clean peer shutdown.
std::int32_t tls_recv_some(const TlsSocket* s,
                           void*            data,
                           std::uint32_t    cap) noexcept;

// Explicit finite per-call I/O deadline. Values 1..k_tls_io_timeout_max_ms are accepted;
// zero/out-of-range/unconnected sockets return -1. TLS verification and
// handshake behavior are unchanged. Existing APIs keep their defaults.
std::int64_t tls_send_all_timeout(const TlsSocket*, const void*,
                                  std::uint32_t len, std::uint32_t timeout_ms) noexcept;
std::int32_t tls_recv_some_timeout(const TlsSocket*, void*,
                                   std::uint32_t cap, std::uint32_t timeout_ms) noexcept;

// Tear down: SSL_shutdown → SSL_free → SSL_CTX_free → close fd.
// Safe to call on a zeroed TlsSocket (no-op).
void tls_close(TlsSocket* s) noexcept;

}  // namespace bolt::net
