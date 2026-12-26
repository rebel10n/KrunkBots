CC ?= cc
CFLAGS ?= -std=c11 -O3 -Wall -Wextra -Werror
LDFLAGS ?= -lm

.PHONY: all test check clean

KN_CORE_OBJS := tactical_planner.o kn_game_adapter.o kn_match_memory.o kn_tool_bus.o
KN_TEST_BINS := tests/test_tactical_planner tests/test_game_adapter tests/test_match_memory

all: krbot_train kn_sleeper kn_krunker kn_dataset kn_scrape kn_promote kn_eval kn_publish kn_spectate kn_explore kn_feed kn_behavior_audit kn_warp_socks5 $(KN_CORE_OBJS)

# The krunker.io transport. Links OpenSSL for the wss:// path; the standalone
# build (without c/kn_policy.c) still speaks the full wire protocol and writes
# real shards, it just does not drive the bot with the policy core.
KN_KRUNKER_LDLIBS ?= -lssl -lcrypto -lm

kn_krunker: kn_krunker.c
	$(CC) $(CFLAGS) -o $@ $< $(KN_KRUNKER_LDLIBS)

# Optional: the transport plus the shared Rust policy core (c/kn_policy.c).
# KR_BOT_CORE is the Rust staticlib built from crates/kr_bot_core.
#   cargo build --release --manifest-path ../crates/kr_bot_core/Cargo.toml
KR_BOT_CORE_DIR ?= ../crates/kr_bot_core
KR_BOT_CORE_LIB ?= $(KR_BOT_CORE_DIR)/target/release/libkr_bot_core.a

kn_krunker_policy: kn_krunker.c kn_policy.c kn_policy.h kn_map_los.c kn_map_los.h $(KR_BOT_CORE_LIB)
	$(CC) $(CFLAGS) -o $@ kn_krunker.c kn_policy.c kn_map_los.c -I. -I$(KR_BOT_CORE_DIR)/include \
		$(KR_BOT_CORE_LIB) $(KN_KRUNKER_LDLIBS) -lpthread -ldl

krbot_train: krbot_train.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

kn_sleeper: kn_sleeper.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

kn_dataset: kn_dataset.c kn_common.h
	$(CC) $(CFLAGS) -o $@ kn_dataset.c -lz $(LDFLAGS)

kn_scrape: kn_scrape.c kn_common.h
	$(CC) $(CFLAGS) -o $@ kn_scrape.c -lz $(LDFLAGS)

kn_promote: kn_promote.c kn_common.h
	$(CC) $(CFLAGS) -o $@ kn_promote.c $(LDFLAGS)

# Real C11 headless truth arena linked directly against KrunkNative's libkn_shared.a.
KN_NATIVE_DIR ?= /home/dev/src/KrunkNative
KN_NATIVE_BUILD ?= $(KN_NATIVE_DIR)/cmake-build-release
KN_ARENA_INCS := -I. -I$(KR_BOT_CORE_DIR)/include \
	-I$(KN_NATIVE_DIR)/shared/include \
	-I$(KN_NATIVE_DIR)/shared/lib/cJSON \
	-I$(KN_NATIVE_DIR)/shared/lib/pcg_basic
KN_ARENA_LIBS := $(KN_NATIVE_BUILD)/libkn_shared.a \
	$(KN_NATIVE_BUILD)/shared/lib/cJSON/libcJSON.a \
	$(KN_NATIVE_BUILD)/shared/lib/pcg_basic/libpcg_basic.a \
	$(KR_BOT_CORE_LIB) -lm -lpthread -ldl

kn_arena_bench: kn_arena_bench.c kn_policy.c kn_policy.h kn_map_los.c kn_map_los.h $(KR_BOT_CORE_LIB)
	$(CC) $(CFLAGS) $(KN_ARENA_INCS) -o $@ kn_arena_bench.c kn_policy.c kn_map_los.c $(KN_ARENA_LIBS)

# Static C11 library exposing kn_arena_eval_batch (link with $(KN_ARENA_LIBS)).
kn_arena_bench_lib.o: kn_arena_bench.c kn_policy.h
	$(CC) $(CFLAGS) -DKN_ARENA_LIB $(KN_ARENA_INCS) -c -o $@ kn_arena_bench.c

libkn_arena_bench.a: kn_arena_bench_lib.o
	ar rcs $@ $<

kn_eval: kn_eval.c kn_common.h
	$(CC) $(CFLAGS) -o $@ kn_eval.c $(LDFLAGS)

kn_publish: kn_publish.c kn_common.h
	$(CC) $(CFLAGS) -o $@ kn_publish.c $(LDFLAGS)

kn_spectate: kn_spectate.c
	$(CC) $(CFLAGS) -o $@ kn_spectate.c -lz $(LDFLAGS)

kn_explore: kn_explore.c kn_explore.h
	$(CC) $(CFLAGS) -o $@ kn_explore.c -lz $(LDFLAGS)

kn_feed: kn_feed.c kn_common.h
	$(CC) $(CFLAGS) -o $@ kn_feed.c -lz $(LDFLAGS) -lpthread

kn_behavior_audit: kn_behavior_audit.c kn_common.h
	$(CC) $(CFLAGS) -o $@ kn_behavior_audit.c $(LDFLAGS)

kn_warp_socks5: kn_warp_socks5.c
	$(CC) $(CFLAGS) -o $@ kn_warp_socks5.c -lpthread

# Shared tactical planner, game adapter, match memory, and tool bus objects
tactical_planner.o: tactical_planner.c tactical_planner.h
	$(CC) $(CFLAGS) -I. -I../include -c -o $@ $<

kn_game_adapter.o: kn_game_adapter.c ../include/kn_game_adapter.h
	$(CC) $(CFLAGS) -I. -I../include -c -o $@ $<

kn_match_memory.o: kn_match_memory.c kn_match_memory.h
	$(CC) $(CFLAGS) -I. -I../include -c -o $@ $<

kn_tool_bus.o: kn_tool_bus.c kn_tool_bus.h ../include/kn_game_adapter.h
	$(CC) $(CFLAGS) -I. -I../include -c -o $@ $<

tests/test_tactical_planner: tests/test_tactical_planner.c tactical_planner.o tactical_planner.h
	$(CC) $(CFLAGS) -I. -I../include -o $@ tests/test_tactical_planner.c tactical_planner.o $(LDFLAGS)

tests/test_game_adapter: tests/test_game_adapter.c kn_game_adapter.o kn_tool_bus.o ../include/kn_game_adapter.h kn_tool_bus.h
	$(CC) $(CFLAGS) -I. -I../include -o $@ tests/test_game_adapter.c kn_game_adapter.o kn_tool_bus.o $(LDFLAGS)

tests/test_match_memory: tests/test_match_memory.c kn_match_memory.o kn_match_memory.h
	$(CC) $(CFLAGS) -I. -I../include -o $@ tests/test_match_memory.c kn_match_memory.o $(LDFLAGS)

check: $(KN_TEST_BINS)
	./tests/test_tactical_planner
	./tests/test_game_adapter
	./tests/test_match_memory

test: all
	./kn_sleeper --self-test
	./kn_krunker --self-test
	./kn_eval --self-test /var/tmp/krunk-data/aim_training/champion.krbot

clean:
	rm -f krbot_train kn_sleeper kn_krunker kn_krunker_policy kn_dataset kn_scrape kn_promote kn_arena_bench kn_arena_bench_lib.o libkn_arena_bench.a libkn_arena_bench.so kn_eval kn_publish kn_spectate kn_explore kn_feed kn_behavior_audit kn_warp_socks5 $(KN_CORE_OBJS) $(KN_TEST_BINS)
