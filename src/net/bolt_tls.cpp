// bolt/net/bolt_tls.cpp — OpenSSL 3.x TLS 1.3 client wrapper.
//
// All platform + OpenSSL includes live in this TU only; the header is
// portable. Windows uses Winsock; POSIX uses standard sockets.
#include "bolt/net/bolt_tls.h"

#include <cassert>
#include <cstddef>
#include <cstring>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
   using sock_t = SOCKET;
   static constexpr sock_t kInvalidSock = INVALID_SOCKET;
#  define BOLT_TLS_CLOSESOCK(s) ::closesocket(s)
#else
#  include <sys/socket.h>
#  include <sys/select.h>
#  include <netinet/in.h>
#  include <arpa/inet.h>
#  include <fcntl.h>
#  include <unistd.h>
#  include <errno.h>
   using sock_t = int;
   static constexpr sock_t kInvalidSock = -1;
#  define BOLT_TLS_CLOSESOCK(s) ::close(s)
#endif

#if defined(BOLT_WITH_TLS)
#  include <openssl/ssl.h>
#  include <openssl/err.h>
#  include <openssl/x509v3.h>
#  include <openssl/pem.h>
#endif

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

#include <chrono>

static_assert(bolt::net::k_tls_io_timeout_max_ms == 60000u, "update BOLT_LIMITS tls_io_timeout_max_ms");

namespace bolt::net {

namespace {

// ---------------------------------------------------------------------------
// Socket helpers — bounded, portable, no allocation.
// ---------------------------------------------------------------------------

// One-shot Winsock init guard. Lazy; init-on-first-connect is fine because
// the runtime serialises through atomic_flag.
#if defined(_WIN32)
struct WinsockInit {
    WinsockInit() noexcept {
        WSADATA d;
        ::WSAStartup(MAKEWORD(2, 2), &d);
    }
};
static void ensure_winsock() noexcept {
    static WinsockInit init;
    (void)init;
}
#else
static void ensure_winsock() noexcept {}
#endif

static bool set_nonblocking(sock_t fd) noexcept {
    assert(fd != kInvalidSock && "set_nonblocking: invalid fd");
#if defined(_WIN32)
    u_long mode = 1;
    return ::ioctlsocket(fd, FIONBIO, &mode) == 0;
#else
    int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl < 0) return false;
    return ::fcntl(fd, F_SETFL, fl | O_NONBLOCK) == 0;
#endif
}

static int last_sock_err() noexcept {
#if defined(_WIN32)
    return ::WSAGetLastError();
#else
    return errno;
#endif
}

static bool sock_in_progress(int err) noexcept {
#if defined(_WIN32)
    return err == WSAEWOULDBLOCK || err == WSAEINPROGRESS;
#else
    return err == EINPROGRESS || err == EAGAIN || err == EWOULDBLOCK;
#endif
}

// Wait until `fd` is readable / writable, bounded by deadline_ms (epoch
// milliseconds). Returns true if ready, false on timeout or error.
static bool sock_wait(sock_t fd, bool want_read, bool want_write,
                      std::int64_t deadline_ms) noexcept {
    assert(fd != kInvalidSock && "sock_wait: invalid fd");
    assert((want_read || want_write) && "sock_wait: must want r or w");

    using clock = std::chrono::steady_clock;
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            clock::now().time_since_epoch()).count();
    std::int64_t remain = deadline_ms - now_ms;
    if (remain <= 0) return false;

    fd_set rfds, wfds;
    FD_ZERO(&rfds);
    FD_ZERO(&wfds);
    if (want_read)  FD_SET(fd, &rfds);
    if (want_write) FD_SET(fd, &wfds);

    timeval tv;
    tv.tv_sec  = static_cast<decltype(tv.tv_sec)>(remain / 1000);
    tv.tv_usec = static_cast<decltype(tv.tv_usec)>((remain % 1000) * 1000);

    const int rc = ::select(static_cast<int>(fd) + 1,
                            want_read ? &rfds : nullptr,
                            want_write ? &wfds : nullptr,
                            nullptr, &tv);
    return rc > 0;
}

static std::int64_t deadline_from(std::uint16_t ms_in, std::uint16_t fallback) noexcept {
    const std::uint16_t ms = ms_in ? ms_in : fallback;
    using clock = std::chrono::steady_clock;
    const auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            clock::now().time_since_epoch()).count();
    return now_ms + static_cast<std::int64_t>(ms);
}

#if defined(BOLT_WITH_TLS)
static bool io_deadline_expired(std::int64_t deadline_ms) noexcept {
    assert(deadline_ms > 0);
    assert(sizeof(deadline_ms) == 8);
    const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return now >= deadline_ms;
}
#endif

// Connect a non-blocking TCP socket to (ipv4 in host order, port).
// Returns kInvalidSock on failure; on success, the returned socket is
// non-blocking and connected.
static sock_t tcp_connect(std::uint32_t ipv4_host, std::uint16_t port,
                          std::int64_t deadline_ms) noexcept {
    ensure_winsock();
    sock_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == kInvalidSock) return kInvalidSock;
#if defined(SO_NOSIGPIPE)
    const int one = 1;
    if (::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one)) != 0) {
        BOLT_TLS_CLOSESOCK(fd);
        return kInvalidSock;
    }
#endif
    if (!set_nonblocking(fd)) {
        BOLT_TLS_CLOSESOCK(fd);
        return kInvalidSock;
    }

    sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    addr.sin_addr.s_addr = htonl(ipv4_host);

    const int rc = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    if (rc == 0) return fd;  // immediate connect (rare)
    if (!sock_in_progress(last_sock_err())) {
        BOLT_TLS_CLOSESOCK(fd);
        return kInvalidSock;
    }
    if (!sock_wait(fd, /*want_read*/false, /*want_write*/true, deadline_ms)) {
        BOLT_TLS_CLOSESOCK(fd);
        return kInvalidSock;
    }
    // Check SO_ERROR — connect can succeed-then-fail (e.g. RST).
    int so_err = 0;
#if defined(_WIN32)
    int slen = sizeof(so_err);
#else
    socklen_t slen = sizeof(so_err);
#endif
    if (::getsockopt(fd, SOL_SOCKET, SO_ERROR,
                     reinterpret_cast<char*>(&so_err), &slen) < 0 || so_err != 0) {
        BOLT_TLS_CLOSESOCK(fd);
        return kInvalidSock;
    }
    return fd;
}

}  // namespace

// ===========================================================================
// BOLT_WITH_TLS=OFF — link-only stubs so consumers still compile.
// ===========================================================================
#if !defined(BOLT_WITH_TLS)

bool tls_client_connect(TlsSocket* out, const TlsConfig*, std::uint32_t,
                        std::uint16_t) noexcept {
    if (out) {
        std::memset(out, 0, sizeof(*out));
        std::snprintf(out->error, sizeof(out->error), "%s", "bolt built without TLS (BOLT_WITH_TLS=OFF)");
    }
    return false;
}
bool tls_client_start(TlsSocket* out, const TlsConfig*, int) noexcept {
    if (out) {
        std::memset(out, 0, sizeof(*out));
        out->fd = -1;
        std::snprintf(out->error, sizeof(out->error), "%s", "bolt built without TLS (BOLT_WITH_TLS=OFF)");
    }
    return false;
}
std::uint32_t tls_pending(const TlsSocket*) noexcept { return 0; }
std::int64_t tls_send_all(const TlsSocket*, const void*, std::uint32_t) noexcept { return -1; }
bool         tls_recv_all(const TlsSocket*, void*, std::uint32_t) noexcept       { return false; }
std::int32_t tls_recv_some(const TlsSocket*, void*, std::uint32_t) noexcept      { return -1; }
std::int64_t tls_send_all_timeout(const TlsSocket*, const void*, std::uint32_t, std::uint32_t) noexcept { return -1; }
std::int32_t tls_recv_some_timeout(const TlsSocket*, void*, std::uint32_t, std::uint32_t) noexcept { return -1; }
void         tls_close(TlsSocket* s) noexcept {
    if (s) std::memset(s, 0, sizeof(*s));
}

#else  // BOLT_WITH_TLS

namespace {

// Default timeouts (ms) when caller passes 0.
static constexpr std::uint16_t kDefaultHandshakeMs = 5000;
static constexpr std::uint16_t kDefaultRecvMs      = 5000;

static void set_error(char* err, const char* fmt, ...) noexcept {
    assert(err != nullptr && fmt != nullptr);
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(err, k_tls_error_max, fmt, ap);
    va_end(ap);
    assert(err[k_tls_error_max - 1] == '\0' || std::strlen(err) < k_tls_error_max);
}

// The newest OpenSSL error-queue reason, then the queue is cleared.
static void openssl_reason(char* out, std::size_t cap) noexcept {
    assert(out != nullptr && cap > 0);
    out[0] = '\0';
    unsigned long last = 0;
    for (int i = 0; i < 64; ++i) {
        const unsigned long e = ERR_get_error();
        if (e == 0) break;
        last = e;
    }
    if (last != 0) ERR_error_string_n(last, out, cap);
    else std::snprintf(out, cap, "%s", "no OpenSSL reason");
}

static bool load_ca_pem(SSL_CTX* ctx, const char* pem, std::uint32_t len) noexcept {
    assert(ctx != nullptr && pem != nullptr);
    if (len == 0 || len > INT32_MAX) return false;
    BIO* bio = BIO_new_mem_buf(pem, static_cast<int>(len));
    if (bio == nullptr) return false;
    X509_STORE* store = SSL_CTX_get_cert_store(ctx);
    std::uint32_t added = 0;
    for (std::uint32_t i = 0; i < 1024; ++i) {
        X509* x = PEM_read_bio_X509(bio, nullptr, nullptr, nullptr);
        if (x == nullptr) break;
        const int ok = X509_STORE_add_cert(store, x);
        X509_free(x);
        if (ok != 1) { BIO_free(bio); return false; }
        ++added;
    }
    ERR_clear_error();  // the read past the last certificate leaves a PEM "no start line"
    BIO_free(bio);
    return added > 0;
}

static bool load_cert_pem(SSL_CTX* ctx, const char* pem, std::uint32_t len) noexcept {
    assert(ctx != nullptr && pem != nullptr);
    if (len == 0 || len > INT32_MAX) return false;
    BIO* bio = BIO_new_mem_buf(pem, static_cast<int>(len));
    if (bio == nullptr) return false;
    X509* leaf = PEM_read_bio_X509(bio, nullptr, nullptr, nullptr);
    bool ok = leaf != nullptr && SSL_CTX_use_certificate(ctx, leaf) == 1;
    if (leaf != nullptr) X509_free(leaf);
    for (std::uint32_t i = 0; ok && i < 64; ++i) {
        X509* x = PEM_read_bio_X509(bio, nullptr, nullptr, nullptr);
        if (x == nullptr) break;
        if (SSL_CTX_add_extra_chain_cert(ctx, x) != 1) { X509_free(x); ok = false; }
    }
    if (ok) ERR_clear_error();
    BIO_free(bio);
    return ok;
}

static bool load_key_pem(SSL_CTX* ctx, const char* pem, std::uint32_t len) noexcept {
    assert(ctx != nullptr && pem != nullptr);
    if (len == 0 || len > INT32_MAX) return false;
    BIO* bio = BIO_new_mem_buf(pem, static_cast<int>(len));
    if (bio == nullptr) return false;
    EVP_PKEY* k = PEM_read_bio_PrivateKey(bio, nullptr, nullptr, nullptr);
    const bool ok = k != nullptr && SSL_CTX_use_PrivateKey(ctx, k) == 1;
    if (k != nullptr) EVP_PKEY_free(k);
    BIO_free(bio);
    return ok;
}

// A statically linked OpenSSL looks where IT was built to look (OPENSSLDIR), not
// where the running distribution keeps its roots. RHEL-family and SUSE systems
// ship one bundle and no hashed directory, so /etc/ssl finds nothing there.
// Debian's /etc/ssl/certs is hashed and Alpine and macOS have /etc/ssl/cert.pem.
static constexpr const char* k_system_ca_bundles[] = {
    "/etc/pki/tls/certs/ca-bundle.crt",  // RHEL, Alma, Rocky, Fedora, Amazon Linux
    "/etc/ssl/ca-bundle.pem",            // SUSE
};

// Adds the distribution's bundle unless the user named a store or OpenSSL's own default file exists.
static void add_system_ca_bundle(SSL_CTX* ctx) noexcept {
    assert(ctx != nullptr);
    if (std::getenv(X509_get_default_cert_file_env()) != nullptr ||
        std::getenv(X509_get_default_cert_dir_env()) != nullptr) return;
    if (std::FILE* f = std::fopen(X509_get_default_cert_file(), "rb")) { std::fclose(f); return; }
    for (const char* bundle : k_system_ca_bundles) {
        if (SSL_CTX_load_verify_locations(ctx, bundle, nullptr) == 1) break;
    }
    ERR_clear_error();  // an absent bundle is not an error: verification then names the missing root
    assert(ERR_peek_error() == 0);
}

static bool configure_trust(SSL_CTX* ctx, const TlsConfig* cfg, char* err) noexcept {
    assert(ctx != nullptr && cfg != nullptr && err != nullptr);
    char why[128];
    if (cfg->ca_pem != nullptr) {
        if (!load_ca_pem(ctx, cfg->ca_pem, cfg->ca_pem_len)) {
            openssl_reason(why, sizeof(why));
            set_error(err, "cannot load CA certificates from PEM (%u bytes): %s",
                      cfg->ca_pem_len, why);
            return false;
        }
        return true;
    }
    if (cfg->ca_path[0] != '\0') {
        if (SSL_CTX_load_verify_locations(ctx, cfg->ca_path, nullptr) != 1) {
            openssl_reason(why, sizeof(why));
            set_error(err, "cannot load CA file '%s': %s", cfg->ca_path, why);
            return false;
        }
        return true;
    }
    // System defaults: the OS / OpenSSL configured root store.
    if (SSL_CTX_set_default_verify_paths(ctx) != 1) {
        openssl_reason(why, sizeof(why));
        set_error(err, "cannot load the system trust store: %s", why);
        return false;
    }
    add_system_ca_bundle(ctx);
    return true;
}

static bool configure_client_cert(SSL_CTX* ctx, const TlsConfig* cfg, char* err) noexcept {
    assert(ctx != nullptr && cfg != nullptr && err != nullptr);
    const bool have_cert = cfg->cert_pem != nullptr || cfg->client_cert_path[0] != '\0';
    const bool have_key  = cfg->key_pem  != nullptr || cfg->client_key_path[0]  != '\0';
    if (!have_cert && !have_key) return true;
    if (have_cert != have_key) {
        set_error(err, "%s", "client certificate and client key must be given together");
        return false;
    }
    char why[128];
    const bool cert_ok = cfg->cert_pem != nullptr
        ? load_cert_pem(ctx, cfg->cert_pem, cfg->cert_pem_len)
        : SSL_CTX_use_certificate_chain_file(ctx, cfg->client_cert_path) == 1;
    if (!cert_ok) {
        openssl_reason(why, sizeof(why));
        set_error(err, "cannot load client certificate: %s", why);
        return false;
    }
    const bool key_ok = cfg->key_pem != nullptr
        ? load_key_pem(ctx, cfg->key_pem, cfg->key_pem_len)
        : SSL_CTX_use_PrivateKey_file(ctx, cfg->client_key_path, SSL_FILETYPE_PEM) == 1;
    if (!key_ok || SSL_CTX_check_private_key(ctx) != 1) {
        openssl_reason(why, sizeof(why));
        set_error(err, "cannot load client key (or it does not match the certificate): %s", why);
        return false;
    }
    return true;
}

// Configure an SSL_CTX from the caller's TlsConfig. Returns nullptr and
// fills `err` on failure (e.g. cert/key load error).
static SSL_CTX* make_ctx(const TlsConfig* cfg, char* err) noexcept {
    assert(cfg != nullptr && "make_ctx: null cfg");
    assert(err != nullptr && "make_ctx: null err");
    SSL_CTX* ctx = SSL_CTX_new(TLS_client_method());
    if (!ctx) { set_error(err, "%s", "SSL_CTX_new failed"); return nullptr; }

    const int floor = cfg->allow_tls12 ? TLS1_2_VERSION : TLS1_3_VERSION;
    if (!SSL_CTX_set_min_proto_version(ctx, floor) ||
        !SSL_CTX_set_max_proto_version(ctx, TLS1_3_VERSION)) {
        SSL_CTX_free(ctx);
        set_error(err, "%s", "cannot set the TLS protocol range");
        return nullptr;
    }

    if (cfg->verify_peer) {
        SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, nullptr);
    } else {
        // insecure_skip_verify is the only path to VERIFY_NONE.
        SSL_CTX_set_verify(ctx,
                           cfg->insecure_skip_verify ? SSL_VERIFY_NONE
                                                     : SSL_VERIFY_PEER,
                           nullptr);
    }
    if (!configure_trust(ctx, cfg, err) || !configure_client_cert(ctx, cfg, err)) {
        SSL_CTX_free(ctx);
        return nullptr;
    }
    return ctx;
}

#if defined(MSG_NOSIGNAL)
// OpenSSL's socket BIO writes with write(), which raises SIGPIPE on a reset
// peer. This BIO sends with MSG_NOSIGNAL so the error comes back as a return
// value. It never closes the fd; tls_close does.
static int nosig_fd(BIO* b) noexcept {
    return static_cast<int>(reinterpret_cast<std::intptr_t>(BIO_get_data(b)));
}

static int nosig_write(BIO* b, const char* buf, int len) {
    assert(b != nullptr && "nosig_write: null bio");
    assert(len >= 0 && "nosig_write: negative len");
    BIO_clear_retry_flags(b);
    const ssize_t n = ::send(nosig_fd(b), buf, static_cast<std::size_t>(len),
                             MSG_NOSIGNAL);
    if (n < 0 && BIO_sock_should_retry(-1)) BIO_set_retry_write(b);
    return static_cast<int>(n);
}

static int nosig_read(BIO* b, char* buf, int len) {
    assert(b != nullptr && "nosig_read: null bio");
    assert(len >= 0 && "nosig_read: negative len");
    if (buf == nullptr) return 0;
    BIO_clear_retry_flags(b);
    const ssize_t n = ::recv(nosig_fd(b), buf, static_cast<std::size_t>(len), 0);
    if (n == 0) {
        BIO_set_flags(b, BIO_FLAGS_IN_EOF);
    } else if (n < 0 && BIO_sock_should_retry(-1)) {
        BIO_set_retry_read(b);
    }
    return static_cast<int>(n);
}

static long nosig_ctrl(BIO* b, int cmd, long num, void* ptr) {
    assert(b != nullptr && "nosig_ctrl: null bio");
    switch (cmd) {
        case BIO_CTRL_FLUSH:
        case BIO_CTRL_DUP:
            return 1;
        case BIO_CTRL_EOF:
            return BIO_test_flags(b, BIO_FLAGS_IN_EOF) != 0 ? 1 : 0;
        case BIO_CTRL_GET_CLOSE:
            return BIO_get_shutdown(b);
        case BIO_CTRL_SET_CLOSE:
            BIO_set_shutdown(b, static_cast<int>(num));
            return 1;
        case BIO_C_GET_FD:
            if (ptr != nullptr) *static_cast<int*>(ptr) = nosig_fd(b);
            return nosig_fd(b);
        default:
            return 0;
    }
}

static const BIO_METHOD* nosig_method() noexcept {
    static BIO_METHOD* const m = []() noexcept -> BIO_METHOD* {
        const int idx = BIO_get_new_index();
        if (idx < 0) return nullptr;
        BIO_METHOD* bm = BIO_meth_new(
            idx | BIO_TYPE_SOURCE_SINK | BIO_TYPE_DESCRIPTOR, "bolt_nosigpipe");
        if (bm == nullptr) return nullptr;
        if (BIO_meth_set_write(bm, nosig_write) != 1 ||
            BIO_meth_set_read(bm, nosig_read) != 1 ||
            BIO_meth_set_ctrl(bm, nosig_ctrl) != 1) {
            BIO_meth_free(bm);
            return nullptr;
        }
        return bm;
    }();
    return m;
}

// Attach fd to ssl through the MSG_NOSIGNAL BIO. Returns false on failure.
static bool attach_fd(SSL* ssl, sock_t fd) noexcept {
    assert(ssl != nullptr && "attach_fd: null ssl");
    assert(fd != kInvalidSock && "attach_fd: invalid fd");
    const BIO_METHOD* m = nosig_method();
    if (m == nullptr) return false;
    BIO* bio = BIO_new(m);
    if (bio == nullptr) return false;
    BIO_set_data(bio, reinterpret_cast<void*>(static_cast<std::intptr_t>(fd)));
    BIO_set_shutdown(bio, BIO_NOCLOSE);
    BIO_set_init(bio, 1);
    SSL_set_bio(ssl, bio, bio);  // ssl owns the single reference
    return true;
}
#else
static bool attach_fd(SSL* ssl, sock_t fd) noexcept {
    assert(ssl != nullptr && "attach_fd: null ssl");
    assert(fd != kInvalidSock && "attach_fd: invalid fd");
    return SSL_set_fd(ssl, static_cast<int>(fd)) == 1;
}
#endif

// Drive a single SSL_connect call inside the bounded handshake loop.
// Returns 1 on success, 0 to keep looping, -1 on hard failure.
static int handshake_step(SSL* ssl, sock_t fd, std::int64_t deadline_ms) noexcept {
    assert(ssl != nullptr && "handshake_step: null ssl");
    assert(fd  != kInvalidSock && "handshake_step: invalid fd");

    const int rc = SSL_connect(ssl);
    if (rc == 1) return 1;
    const int err = SSL_get_error(ssl, rc);
    if (err == SSL_ERROR_WANT_READ) {
        return sock_wait(fd, /*r*/true, /*w*/false, deadline_ms) ? 0 : -1;
    }
    if (err == SSL_ERROR_WANT_WRITE) {
        return sock_wait(fd, /*r*/false, /*w*/true, deadline_ms) ? 0 : -1;
    }
    return -1;
}

// The handshake failed: say why, most specific first.
static void handshake_reason(SSL* ssl, const TlsConfig* cfg, bool timed_out,
                             char* err) noexcept {
    assert(ssl != nullptr && cfg != nullptr && err != nullptr);
    const long vr = SSL_get_verify_result(ssl);
    char why[128];
    openssl_reason(why, sizeof(why));
    if (vr != X509_V_OK) {
        set_error(err, "certificate verify failed for '%s': %s",
                  cfg->server_name, X509_verify_cert_error_string(vr));
        return;
    }
    if (timed_out) {
        set_error(err, "TLS handshake timed out after %u ms",
                  unsigned(cfg->handshake_timeout_ms ? cfg->handshake_timeout_ms
                                                     : kDefaultHandshakeMs));
        return;
    }
    set_error(err, "TLS handshake failed: %s", why);
}

// Drive SSL_connect on a connected socket. On success the socket owns
// ctx/ssl/fd; on failure ctx/ssl are freed and fd is left open.
static bool start_on_fd(TlsSocket* out, const TlsConfig* cfg, sock_t fd,
                        std::int64_t hs_deadline) noexcept {
    assert(out != nullptr && cfg != nullptr);
    assert(fd != kInvalidSock);
    SSL_CTX* ctx = make_ctx(cfg, out->error);
    if (!ctx) return false;
    SSL* ssl = SSL_new(ctx);
    if (!ssl) { SSL_CTX_free(ctx); set_error(out->error, "%s", "SSL_new failed"); return false; }
    if (!attach_fd(ssl, fd)) {
        SSL_free(ssl); SSL_CTX_free(ctx);
        set_error(out->error, "%s", "cannot attach the socket to the TLS session");
        return false;
    }
    if (cfg->server_name[0] != '\0') {
        // SNI. An IP literal is not a valid SNI name, but servers ignore it.
        SSL_set_tlsext_host_name(ssl, cfg->server_name);
        if (cfg->verify_peer && !cfg->skip_hostname_check) {
            X509_VERIFY_PARAM* p = SSL_get0_param(ssl);
            X509_VERIFY_PARAM_set_hostflags(p, X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS);
            // An IP literal is checked against the IP SAN, a name against DNS SANs.
            const bool is_ip = X509_VERIFY_PARAM_set1_ip_asc(p, cfg->server_name) == 1;
            ERR_clear_error();
            if (!is_ip && X509_VERIFY_PARAM_set1_host(p, cfg->server_name, 0) != 1) {
                SSL_free(ssl); SSL_CTX_free(ctx);
                set_error(out->error, "invalid server name '%s'", cfg->server_name);
                return false;
            }
        }
    } else if (cfg->verify_peer && !cfg->skip_hostname_check) {
        SSL_free(ssl); SSL_CTX_free(ctx);
        set_error(out->error, "%s", "hostname verification needs a server name");
        return false;
    }
    bool timed_out = false;
    for (int spins = 0; spins < 256; ++spins) {
        const int st = handshake_step(ssl, fd, hs_deadline);
        if (st == 1) {
            out->ssl_ctx        = ctx;
            out->ssl            = ssl;
            out->fd             = static_cast<int>(fd);
            out->handshake_done = true;
            out->recv_timeout_ms = cfg->recv_timeout_ms;
            out->error[0]       = '\0';
            return true;
        }
        if (st < 0) {
            timed_out = io_deadline_expired(hs_deadline);
            break;
        }
    }
    handshake_reason(ssl, cfg, timed_out, out->error);
    SSL_free(ssl); SSL_CTX_free(ctx);
    return false;
}

}  // namespace

bool tls_client_connect(TlsSocket* out, const TlsConfig* cfg,
                        std::uint32_t ipv4, std::uint16_t port) noexcept {
    assert(out != nullptr && "tls_client_connect: null out");
    assert(cfg != nullptr && "tls_client_connect: null cfg");

    std::memset(out, 0, sizeof(*out));
    out->fd = static_cast<int>(kInvalidSock);

    const std::int64_t hs_deadline =
        deadline_from(cfg->handshake_timeout_ms, kDefaultHandshakeMs);

    sock_t fd = tcp_connect(ipv4, port, hs_deadline);
    if (fd == kInvalidSock) {
        set_error(out->error, "TCP connect to port %u failed", unsigned(port));
        return false;
    }
    if (!start_on_fd(out, cfg, fd, hs_deadline)) {
        BOLT_TLS_CLOSESOCK(fd);
        out->fd = static_cast<int>(kInvalidSock);
        return false;
    }
    return true;
}

bool tls_client_start(TlsSocket* out, const TlsConfig* cfg, int fd_in) noexcept {
    assert(out != nullptr && "tls_client_start: null out");
    assert(cfg != nullptr && "tls_client_start: null cfg");
    std::memset(out, 0, sizeof(*out));
    out->fd = static_cast<int>(kInvalidSock);
    const sock_t fd = static_cast<sock_t>(fd_in);
    if (fd_in < 0 || fd == kInvalidSock) {
        set_error(out->error, "%s", "tls_client_start: socket is not open");
        return false;
    }
    if (!set_nonblocking(fd)) {
        set_error(out->error, "%s", "tls_client_start: cannot make the socket non-blocking");
        return false;
    }
    const std::int64_t hs_deadline =
        deadline_from(cfg->handshake_timeout_ms, kDefaultHandshakeMs);
    const bool ok = start_on_fd(out, cfg, fd, hs_deadline);
    assert(ok == out->handshake_done);
    return ok;
}

std::uint32_t tls_pending(const TlsSocket* s) noexcept {
    assert(s != nullptr && "tls_pending: null s");
    if (!s->handshake_done || s->ssl == nullptr) return 0;
    const int n = SSL_pending(static_cast<SSL*>(s->ssl));
    return n > 0 ? static_cast<std::uint32_t>(n) : 0u;
}

std::int64_t tls_send_all(const TlsSocket* s, const void* data,
                          std::uint32_t len) noexcept {
    return tls_send_all_timeout(s, data, len, s->recv_timeout_ms != 0 ? s->recv_timeout_ms : kDefaultRecvMs);
}

std::int64_t tls_send_all_timeout(const TlsSocket* s, const void* data,
                          std::uint32_t len, std::uint32_t timeout_ms) noexcept {
    assert(s != nullptr && "tls_send_all: null s");
    assert(data != nullptr && "tls_send_all: null data");
    if (!s->handshake_done || !s->ssl || timeout_ms == 0 || timeout_ms > k_tls_io_timeout_max_ms || len > INT32_MAX) return -1;
    SSL* ssl = static_cast<SSL*>(s->ssl);
    const sock_t fd = static_cast<sock_t>(s->fd);

    const std::int64_t deadline = deadline_from(static_cast<std::uint16_t>(timeout_ms), kDefaultRecvMs);

    std::uint32_t off = 0;
    while (off < len) {
        if (io_deadline_expired(deadline)) return -1;
        const std::uint32_t chunk = len - off;
        const int rc = SSL_write(ssl, static_cast<const char*>(data) + off,
                                 static_cast<int>(chunk));
        if (rc > 0) { off += static_cast<std::uint32_t>(rc); continue; }
        const int err = SSL_get_error(ssl, rc);
        if (err == SSL_ERROR_WANT_READ) {
            if (!sock_wait(fd, true, false, deadline)) return -1;
        } else if (err == SSL_ERROR_WANT_WRITE) {
            if (!sock_wait(fd, false, true, deadline)) return -1;
        } else {
            return -1;
        }
    }
    return static_cast<std::int64_t>(off);
}

bool tls_recv_all(const TlsSocket* s, void* data, std::uint32_t len) noexcept {
    assert(s != nullptr && "tls_recv_all: null s");
    assert(data != nullptr && "tls_recv_all: null data");
    if (!s->handshake_done || !s->ssl) return false;
    SSL* ssl = static_cast<SSL*>(s->ssl);
    const sock_t fd = static_cast<sock_t>(s->fd);
    // A deadline without progress: a large body over a slow or throttled link
    // keeps reading while bytes arrive.
    std::int64_t deadline = deadline_from(s->recv_timeout_ms, kDefaultRecvMs);

    std::uint32_t off = 0;
    while (off < len) {
        const int rc = SSL_read(ssl, static_cast<char*>(data) + off,
                                static_cast<int>(len - off));
        if (rc > 0) {
            off += static_cast<std::uint32_t>(rc);
            deadline = deadline_from(s->recv_timeout_ms, kDefaultRecvMs);
            continue;
        }
        const int err = SSL_get_error(ssl, rc);
        if (err == SSL_ERROR_WANT_READ) {
            if (!sock_wait(fd, true, false, deadline)) return false;
        } else if (err == SSL_ERROR_WANT_WRITE) {
            if (!sock_wait(fd, false, true, deadline)) return false;
        } else {
            return false;
        }
    }
    return true;
}

std::int32_t tls_recv_some(const TlsSocket* s, void* data,
                           std::uint32_t cap) noexcept {
    return tls_recv_some_timeout(s, data, cap, s->recv_timeout_ms != 0 ? s->recv_timeout_ms : kDefaultRecvMs);
}

std::int32_t tls_recv_some_timeout(const TlsSocket* s, void* data,
                           std::uint32_t cap, std::uint32_t timeout_ms) noexcept {
    assert(s != nullptr && "tls_recv_some: null s");
    assert(data != nullptr && "tls_recv_some: null data");
    if (!s->handshake_done || !s->ssl || cap == 0 || timeout_ms == 0 || timeout_ms > k_tls_io_timeout_max_ms || cap > INT32_MAX) return -1;
    SSL* ssl = static_cast<SSL*>(s->ssl);
    const sock_t fd = static_cast<sock_t>(s->fd);
    const std::int64_t deadline = deadline_from(static_cast<std::uint16_t>(timeout_ms), kDefaultRecvMs);

    for (int spins = 0; spins < 256; ++spins) {
        if (io_deadline_expired(deadline)) return -1;
        const int rc = SSL_read(ssl, data, static_cast<int>(cap));
        if (rc > 0) return static_cast<std::int32_t>(rc);
        const int err = SSL_get_error(ssl, rc);
        if (err == SSL_ERROR_ZERO_RETURN) return 0;
        if (err == SSL_ERROR_WANT_READ) {
            if (!sock_wait(fd, true, false, deadline)) return -1;
        } else if (err == SSL_ERROR_WANT_WRITE) {
            if (!sock_wait(fd, false, true, deadline)) return -1;
        } else {
            return -1;
        }
    }
    return -1;
}

void tls_close(TlsSocket* s) noexcept {
    if (!s) return;
    if (s->ssl) {
        SSL* ssl = static_cast<SSL*>(s->ssl);
        // Best-effort shutdown; ignore errors (peer may already be gone).
        (void)SSL_shutdown(ssl);
        SSL_free(ssl);
    }
    if (s->ssl_ctx) SSL_CTX_free(static_cast<SSL_CTX*>(s->ssl_ctx));
    if (s->fd >= 0 && static_cast<sock_t>(s->fd) != kInvalidSock) {
        BOLT_TLS_CLOSESOCK(static_cast<sock_t>(s->fd));
    }
    std::memset(s, 0, sizeof(*s));
}

#endif  // BOLT_WITH_TLS

}  // namespace bolt::net
