CC ?= gcc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror

all: colab_scheduler quota_budget

colab_scheduler: colab_scheduler.c
	$(CC) $(CFLAGS) -o $@ $<

quota_budget: quota_budget.c
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f colab_scheduler quota_budget

.PHONY: all clean
