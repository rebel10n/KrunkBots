CC ?= cc
CFLAGS ?= -std=c11 -O3 -Wall -Wextra -Werror
LDFLAGS ?= -lm

.PHONY: all test clean

all: krbot_train kn_sleeper

krbot_train: krbot_train.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

kn_sleeper: kn_sleeper.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

test: all
	./kn_sleeper --self-test

clean:
	rm -f krbot_train kn_sleeper
