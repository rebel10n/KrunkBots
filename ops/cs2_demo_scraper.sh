#!/usr/bin/env bash
set -euo pipefail

export PATH="/home/dev/.local/bin:/usr/local/bin:/usr/bin:/bin"

mkdir -p /var/tmp/krunk-data/cs2
exec /usr/bin/flock -n -E 0 /var/tmp/krunk-data/cs2/cs2_demo_scraper_sh.lock \
  /usr/bin/nice -n 15 \
  /home/dev/src/krunkbots/c/kn_scrape "$@"
