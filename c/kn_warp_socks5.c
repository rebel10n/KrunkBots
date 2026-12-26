/* Pure C11 mark-pinned SOCKS5 listener for WARP egress tunnels on edge.
 * Usage: kn_warp_socks5 <port>:<hex_mark> [<port>:<hex_mark> ...]
 * Example: kn_warp_socks5 11124:0x771a 11125:0x771b ...
 * Zero Python, zero external deps (libc + pthread only). */
#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

typedef struct {
    int port;
    uint32_t mark;
} listener_cfg_t;

typedef struct {
    int cfd;
    uint32_t mark;
} conn_arg_t;

static int read_exact(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, p + got, n - got, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        sent += (size_t)w;
    }
    return 0;
}

static uint8_t errno_to_socks5_rep(int err) {
    switch (err) {
        case ENETUNREACH:
        case ENETDOWN:
            return 0x03; /* Network unreachable */
        case EHOSTUNREACH:
        case EHOSTDOWN:
        case ETIMEDOUT:
            return 0x04; /* Host unreachable */
        case ECONNREFUSED:
            return 0x05; /* Connection refused */
        default:
            return 0x05;
    }
}

static int connect_marked(const char *host, uint16_t port, uint32_t mark, uint8_t *rep_out) {
    struct addrinfo hints, *res = NULL, *ai;
    char port_str[16];
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    snprintf(port_str, sizeof(port_str), "%u", (unsigned)port);
    int gai = getaddrinfo(host, port_str, &hints, &res);
    if (gai != 0 || !res) {
        fprintf(stderr, "getaddrinfo failed mark=0x%x host=%s port=%u: %s\n",
                mark, host, (unsigned)port, gai_strerror(gai));
        if (rep_out) *rep_out = 0x04;
        return -1;
    }
    int fd = -1;
    int last_err = 0;
    for (ai = res; ai != NULL; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype | SOCK_CLOEXEC, ai->ai_protocol);
        if (fd < 0) {
            last_err = errno;
            continue;
        }
        int m = (int)mark;
        if (setsockopt(fd, SOL_SOCKET, SO_MARK, &m, sizeof(m)) < 0) {
            last_err = errno;
            fprintf(stderr, "SO_MARK failed mark=0x%x host=%s port=%u errno=%d (%s)\n",
                    mark, host, (unsigned)port, last_err, strerror(last_err));
            close(fd);
            fd = -1;
            continue;
        }
        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));

        int flags = fcntl(fd, F_GETFL, 0);
        if (flags >= 0) (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);

        int crc = connect(fd, ai->ai_addr, ai->ai_addrlen);
        if (crc < 0 && errno == EINPROGRESS) {
            struct pollfd pfd;
            pfd.fd = fd;
            pfd.events = POLLOUT;
            int pr;
            do {
                pr = poll(&pfd, 1, 4000);
            } while (pr < 0 && errno == EINTR);
            if (pr == 0) {
                last_err = ETIMEDOUT;
                fprintf(stderr, "connect timeout mark=0x%x host=%s port=%u errno=%d (%s)\n",
                        mark, host, (unsigned)port, last_err, strerror(last_err));
                close(fd);
                fd = -1;
                continue;
            }
            if (pr < 0) {
                last_err = errno;
                fprintf(stderr, "connect poll failed mark=0x%x host=%s port=%u errno=%d (%s)\n",
                        mark, host, (unsigned)port, last_err, strerror(last_err));
                close(fd);
                fd = -1;
                continue;
            }
            int soerr = 0;
            socklen_t sl = sizeof(soerr);
            if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &sl) < 0) {
                last_err = errno;
                fprintf(stderr, "connect getsockopt failed mark=0x%x host=%s port=%u errno=%d (%s)\n",
                        mark, host, (unsigned)port, last_err, strerror(last_err));
                close(fd);
                fd = -1;
                continue;
            }
            if (soerr != 0) {
                last_err = soerr;
                fprintf(stderr, "connect failed mark=0x%x host=%s port=%u errno=%d (%s)\n",
                        mark, host, (unsigned)port, last_err, strerror(last_err));
                close(fd);
                fd = -1;
                continue;
            }
        } else if (crc < 0) {
            last_err = errno;
            fprintf(stderr, "connect failed mark=0x%x host=%s port=%u errno=%d (%s)\n",
                    mark, host, (unsigned)port, last_err, strerror(last_err));
            close(fd);
            fd = -1;
            continue;
        }

        if (flags >= 0) (void)fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
        break;
    }
    freeaddrinfo(res);
    if (fd < 0 && rep_out) {
        *rep_out = errno_to_socks5_rep(last_err);
    }
    return fd;
}

static void relay_loop(int a, int b) {
    int fds[2] = {a, b};
    int eof[2] = {0, 0};
    struct pollfd pfds[2];
    uint8_t buf[32768];
    pfds[0].fd = a;
    pfds[0].events = POLLIN;
    pfds[1].fd = b;
    pfds[1].events = POLLIN;
    while (!eof[0] || !eof[1]) {
        int rc = poll(pfds, 2, 120000);
        if (rc <= 0) {
            if (rc < 0 && errno == EINTR) continue;
            break;
        }
        for (int i = 0; i < 2; ++i) {
            if (eof[i]) continue;
            if (pfds[i].revents & (POLLERR | POLLNVAL)) return;
            if (pfds[i].revents & (POLLIN | POLLHUP)) {
                ssize_t n = recv(fds[i], buf, sizeof(buf), 0);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    return;
                }
                if (n == 0) {
                    eof[i] = 1;
                    pfds[i].fd = -1;
                    pfds[i].events = 0;
                    shutdown(fds[1 - i], SHUT_WR);
                    continue;
                }
                if (write_all(fds[1 - i], buf, (size_t)n) < 0) return;
            }
        }
    }
}

static void *conn_thread(void *vp) {
    conn_arg_t *arg = (conn_arg_t *)vp;
    int cfd = arg->cfd;
    uint32_t mark = arg->mark;
    free(arg);

    struct timeval tv = {10, 0};
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    uint8_t hdr[2];
    if (read_exact(cfd, hdr, 2) < 0 || hdr[0] != 5) goto done;
    uint8_t methods[256];
    if (hdr[1] > 0 && read_exact(cfd, methods, hdr[1]) < 0) goto done;
    uint8_t auth_ok[2] = {5, 0};
    if (write_all(cfd, auth_ok, 2) < 0) goto done;

    uint8_t req[4];
    if (read_exact(cfd, req, 4) < 0 || req[0] != 5 || req[1] != 1) {
        uint8_t rep[10] = {5, 7, 0, 1, 0, 0, 0, 0, 0, 0};
        (void)write_all(cfd, rep, 10);
        goto done;
    }
    char host[256];
    memset(host, 0, sizeof(host));
    if (req[3] == 1) {
        uint8_t ip4[4];
        if (read_exact(cfd, ip4, 4) < 0) goto done;
        snprintf(host, sizeof(host), "%u.%u.%u.%u", ip4[0], ip4[1], ip4[2], ip4[3]);
    } else if (req[3] == 3) {
        uint8_t len = 0;
        if (read_exact(cfd, &len, 1) < 0 || len == 0) goto done;
        if (read_exact(cfd, host, len) < 0) goto done;
        host[len] = '\0';
    } else if (req[3] == 4) {
        uint8_t ip6[16];
        if (read_exact(cfd, ip6, 16) < 0) goto done;
        if (!inet_ntop(AF_INET6, ip6, host, sizeof(host))) goto done;
    } else {
        uint8_t rep[10] = {5, 8, 0, 1, 0, 0, 0, 0, 0, 0};
        (void)write_all(cfd, rep, 10);
        goto done;
    }
    uint8_t pbuf[2];
    if (read_exact(cfd, pbuf, 2) < 0) goto done;
    uint16_t port = (uint16_t)(((uint16_t)pbuf[0] << 8) | pbuf[1]);

    uint8_t rep_code = 0x05;
    int ufd = connect_marked(host, port, mark, &rep_code);
    if (ufd < 0) {
        uint8_t rep[10] = {5, rep_code, 0, 1, 0, 0, 0, 0, 0, 0};
        (void)write_all(cfd, rep, 10);
        goto done;
    }

    uint8_t ok[10] = {5, 0, 0, 1, 0, 0, 0, 0, 0, 0};
    if (write_all(cfd, ok, 10) < 0) {
        close(ufd);
        goto done;
    }
    tv.tv_sec = 0;
    tv.tv_usec = 0;
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));

    relay_loop(cfd, ufd);
    close(ufd);
done:
    close(cfd);
    return NULL;
}

static void *listener_thread(void *vp) {
    listener_cfg_t *cfg = (listener_cfg_t *)vp;
    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
        perror("socket");
        return NULL;
    }
    int one = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)cfg->port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(sfd, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        fprintf(stderr, "bind 127.0.0.1:%d failed: %s\n", cfg->port, strerror(errno));
        close(sfd);
        return NULL;
    }
    if (listen(sfd, 128) < 0) {
        perror("listen");
        close(sfd);
        return NULL;
    }
    fprintf(stderr, "listening 127.0.0.1:%d -> mark=0x%x\n", cfg->port, cfg->mark);
    for (;;) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        conn_arg_t *arg = (conn_arg_t *)malloc(sizeof(*arg));
        if (!arg) {
            close(cfd);
            continue;
        }
        arg->cfd = cfd;
        arg->mark = cfg->mark;
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        pthread_attr_setstacksize(&attr, 256 * 1024);
        if (pthread_create(&th, &attr, conn_thread, arg) != 0) {
            free(arg);
            close(cfd);
        }
        pthread_attr_destroy(&attr);
    }
    close(sfd);
    return NULL;
}

int main(int argc, char **argv) {
    signal(SIGPIPE, SIG_IGN);
    if (argc < 2) {
        fprintf(stderr, "usage: %s <port>:<hex_mark> ...\n", argv[0]);
        return 1;
    }
    int n = argc - 1;
    listener_cfg_t *cfgs = (listener_cfg_t *)calloc((size_t)n, sizeof(*cfgs));
    pthread_t *ths = (pthread_t *)calloc((size_t)n, sizeof(*ths));
    if (!cfgs || !ths) return 1;
    for (int i = 0; i < n; ++i) {
        char *colon = strchr(argv[i + 1], ':');
        if (!colon) {
            fprintf(stderr, "bad arg: %s\n", argv[i + 1]);
            return 1;
        }
        cfgs[i].port = atoi(argv[i + 1]);
        cfgs[i].mark = (uint32_t)strtoul(colon + 1, NULL, 0);
        if (pthread_create(&ths[i], NULL, listener_thread, &cfgs[i]) != 0) {
            perror("pthread_create");
            return 1;
        }
    }
    for (int i = 0; i < n; ++i) {
        pthread_join(ths[i], NULL);
    }
    return 0;
}
