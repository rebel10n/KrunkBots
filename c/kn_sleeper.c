/* Pure-C11 headless sleeper / telemetry client for KrunkBots (zero Python deps).
 * Connects via HTTP CONNECT proxy (default http://127.0.0.1:51680) and sends
 * an optional X-Forwarded-For header on HTTP/WebSocket upgrade requests.
 */
#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <netdb.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#define DEFAULT_PROXY_URL "http://127.0.0.1:51680"

static int has_crlf(const char *s) {
    if (!s) return 0;
    for (; *s; s++) {
        if (*s == '\r' || *s == '\n') return 1;
    }
    return 0;
}

static int parse_host_port(const char *url, char *host, size_t host_cap, int *port, char *path, size_t path_cap) {
    const char *p = strstr(url, "://");
    p = p ? (p + 3) : url;
    const char *slash = strchr(p, '/');
    size_t auth_len = slash ? (size_t)(slash - p) : strlen(p);
    if (slash) snprintf(path, path_cap, "%s", slash);
    else snprintf(path, path_cap, "/");

    const char *colon = memchr(p, ':', auth_len);
    if (colon) {
        size_t hlen = (size_t)(colon - p);
        if (hlen == 0 || hlen >= host_cap) return -1;
        memcpy(host, p, hlen);
        host[hlen] = '\0';
        *port = atoi(colon + 1);
    } else {
        if (auth_len == 0 || auth_len >= host_cap) return -1;
        memcpy(host, p, auth_len);
        host[auth_len] = '\0';
        *port = (strncmp(url, "wss://", 6) == 0 || strncmp(url, "https://", 8) == 0) ? 443 : 80;
    }
    return (*port > 0 && *port <= 65535) ? 0 : -1;
}

static int tcp_connect(const char *host, int port) {
    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%d", port);
    struct addrinfo hints, *res = NULL;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, port_str, &hints, &res) != 0) return -1;
    int fd = -1;
    for (struct addrinfo *it = res; it; it = it->ai_next) {
        fd = socket(it->ai_family, it->ai_socktype, it->ai_protocol);
        if (fd < 0) continue;
        if (connect(fd, it->ai_addr, it->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

static int send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n <= 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int recv_until_hdr_end(int fd, char *out, size_t cap) {
    size_t tot = 0;
    while (tot + 1 < cap) {
        ssize_t n = recv(fd, out + tot, cap - 1 - tot, 0);
        if (n <= 0) return -1;
        tot += (size_t)n;
        out[tot] = '\0';
        if (strstr(out, "\r\n\r\n")) return (int)tot;
    }
    return -1;
}

int build_connect_req(char *out, size_t cap, const char *dst_host, int dst_port) {
    if (has_crlf(dst_host)) return -1;
    return snprintf(out, cap, "CONNECT %s:%d HTTP/1.1\r\nHost: %s:%d\r\n\r\n",
                    dst_host, dst_port, dst_host, dst_port);
}

int build_ws_upgrade_req(char *out, size_t cap, const char *host, int port,
                         const char *path, const char *origin, const char *xff) {
    if (has_crlf(host) || has_crlf(path) || has_crlf(origin) || has_crlf(xff)) return -1;
    int n = snprintf(out, cap,
                     "GET %s HTTP/1.1\r\n"
                     "Host: %s:%d\r\n"
                     "Upgrade: websocket\r\n"
                     "Connection: Upgrade\r\n"
                     "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                     "Sec-WebSocket-Version: 13\r\n",
                     path, host, port);
    if (n < 0 || (size_t)n >= cap) return -1;
    if (origin && *origin) {
        int m = snprintf(out + n, cap - (size_t)n, "Origin: %s\r\n", origin);
        if (m < 0 || (size_t)(n + m) >= cap) return -1;
        n += m;
    }
    if (xff && *xff) {
        int m = snprintf(out + n, cap - (size_t)n, "X-Forwarded-For: %s\r\n", xff);
        if (m < 0 || (size_t)(n + m) >= cap) return -1;
        n += m;
    }
    int m = snprintf(out + n, cap - (size_t)n, "\r\n");
    if (m < 0 || (size_t)(n + m) >= cap) return -1;
    return n + m;
}

static int run_self_test(void) {
    char req[1024];
    int n = build_connect_req(req, sizeof(req), "127.0.0.1", 21015);
    if (n <= 0 || !strstr(req, "CONNECT 127.0.0.1:21015 HTTP/1.1\r\n")) {
        fprintf(stderr, "FAIL: CONNECT req framing\n");
        return 1;
    }
    n = build_ws_upgrade_req(req, sizeof(req), "rust.krunk.io", 443, "/ws", "https://rust.krunk.io", "203.0.113.42");
    if (n <= 0 || !strstr(req, "X-Forwarded-For: 203.0.113.42\r\n") || !strstr(req, "Upgrade: websocket\r\n")) {
        fprintf(stderr, "FAIL: WS upgrade req framing\n");
        return 1;
    }
    if (build_ws_upgrade_req(req, sizeof(req), "rust.krunk.io", 443, "/ws", "https://rust.krunk.io", "1.2.3.4\r\nBad: 1") >= 0) {
        fprintf(stderr, "FAIL: CRLF injection was not rejected\n");
        return 1;
    }

    char ph[128], pp[128];
    int pport = 0;
    if (parse_host_port(DEFAULT_PROXY_URL, ph, sizeof(ph), &pport, pp, sizeof(pp)) != 0 ||
        strcmp(ph, "127.0.0.1") != 0 || pport != 51680) {
        fprintf(stderr, "FAIL: default proxy parse (%s:%d)\n", ph, pport);
        return 1;
    }

    /* Loopback mock HTTP CONNECT proxy test on an ephemeral port (never touches 51680). */
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = 0;
    if (lfd < 0 || bind(lfd, (struct sockaddr *)&sa, sizeof(sa)) != 0 || listen(lfd, 1) != 0) {
        fprintf(stderr, "FAIL: loopback bind/listen\n");
        return 1;
    }
    socklen_t sl = sizeof(sa);
    getsockname(lfd, (struct sockaddr *)&sa, &sl);
    int mock_port = ntohs(sa.sin_port);

    pid_t pid = fork();
    if (pid == 0) {
        int cfd = accept(lfd, NULL, NULL);
        char buf[1024];
        if (cfd >= 0 && recv_until_hdr_end(cfd, buf, sizeof(buf)) > 0) {
            const char *ok = "HTTP/1.1 200 Connection Established\r\n\r\n";
            (void)send_all(cfd, ok, strlen(ok));
            if (recv_until_hdr_end(cfd, buf, sizeof(buf)) > 0 && strstr(buf, "X-Forwarded-For: 198.51.100.7\r\n")) {
                const char *sw = "HTTP/1.1 101 Switching Protocols\r\n\r\n";
                (void)send_all(cfd, sw, strlen(sw));
            }
            close(cfd);
        }
        close(lfd);
        _exit(0);
    }

    int fd = tcp_connect("127.0.0.1", mock_port);
    if (fd < 0) { fprintf(stderr, "FAIL: connect mock proxy\n"); return 1; }
    char resp[2048];
    build_connect_req(req, sizeof(req), "127.0.0.1", 21015);
    if (send_all(fd, req, strlen(req)) != 0 || recv_until_hdr_end(fd, resp, sizeof(resp)) <= 0 || !strstr(resp, " 200 ")) {
        fprintf(stderr, "FAIL: CONNECT handshake\n");
        close(fd); close(lfd);
        return 1;
    }
    build_ws_upgrade_req(req, sizeof(req), "127.0.0.1", 21015, "/ws", "https://rust.krunk.io", "198.51.100.7");
    if (send_all(fd, req, strlen(req)) != 0 || recv_until_hdr_end(fd, resp, sizeof(resp)) <= 0 || !strstr(resp, " 101 ")) {
        fprintf(stderr, "FAIL: WS upgrade through CONNECT proxy\n");
        close(fd); close(lfd);
        return 1;
    }
    close(fd);
    close(lfd);
    printf("PASS: kn_sleeper self-test (default_proxy=%s, CONNECT tunnel, X-Forwarded-For, CRLF reject)\n", DEFAULT_PROXY_URL);
    return 0;
}

int main(int argc, char **argv) {
    const char *ws_url = NULL;
    const char *proxy_url = DEFAULT_PROXY_URL;
    const char *origin = "https://rust.krunk.io";
    const char *xff = NULL;
    int self_test = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test") == 0) self_test = 1;
        else if (strcmp(argv[i], "--url") == 0 && i + 1 < argc) ws_url = argv[++i];
        else if (strcmp(argv[i], "--proxy") == 0 && i + 1 < argc) proxy_url = argv[++i];
        else if (strcmp(argv[i], "--origin") == 0 && i + 1 < argc) origin = argv[++i];
        else if (strcmp(argv[i], "--xff") == 0 && i + 1 < argc) xff = argv[++i];
        else {
            fprintf(stderr, "usage: %s [--self-test] [--url ws://...] [--proxy http://127.0.0.1:51680] [--xff IP] [--origin URL]\n", argv[0]);
            return 1;
        }
    }
    if (self_test) return run_self_test();
    if (!ws_url) {
        fprintf(stderr, "error: --url or --self-test required\n");
        return 1;
    }
    if (has_crlf(xff) || has_crlf(origin)) {
        fprintf(stderr, "error: CRLF not allowed in headers\n");
        return 1;
    }

    char dhost[256], dpath[512];
    int dport = 0;
    if (parse_host_port(ws_url, dhost, sizeof(dhost), &dport, dpath, sizeof(dpath)) != 0) {
        fprintf(stderr, "error: bad --url %s\n", ws_url);
        return 1;
    }

    int fd = -1;
    char req[2048], resp[4096];
    if (proxy_url && *proxy_url) {
        char phost[256], ppath[128];
        int pport = 0;
        if (parse_host_port(proxy_url, phost, sizeof(phost), &pport, ppath, sizeof(ppath)) != 0) {
            fprintf(stderr, "error: bad --proxy %s\n", proxy_url);
            return 1;
        }
        fd = tcp_connect(phost, pport);
        if (fd < 0) { perror("proxy connect"); return 1; }
        int n = build_connect_req(req, sizeof(req), dhost, dport);
        if (n < 0 || send_all(fd, req, (size_t)n) != 0 ||
            recv_until_hdr_end(fd, resp, sizeof(resp)) <= 0 || !strstr(resp, " 200 ")) {
            fprintf(stderr, "error: proxy CONNECT failed for %s:%d via %s\n", dhost, dport, proxy_url);
            close(fd);
            return 1;
        }
    } else {
        fd = tcp_connect(dhost, dport);
        if (fd < 0) { perror("connect"); return 1; }
    }

    int n = build_ws_upgrade_req(req, sizeof(req), dhost, dport, dpath, origin, xff);
    if (n < 0 || send_all(fd, req, (size_t)n) != 0 || recv_until_hdr_end(fd, resp, sizeof(resp)) <= 0) {
        fprintf(stderr, "error: WebSocket upgrade failed\n");
        close(fd);
        return 1;
    }
    if (!strstr(resp, " 101 ")) {
        char *eol = strstr(resp, "\r\n");
        if (eol) *eol = '\0';
        fprintf(stderr, "error: upgrade rejected: %s\n", resp);
        close(fd);
        return 1;
    }
    printf("CONNECTED url=%s proxy=%s xff=%s\n", ws_url, (proxy_url && *proxy_url) ? proxy_url : "direct", xff ? xff : "none");
    close(fd);
    return 0;
}
