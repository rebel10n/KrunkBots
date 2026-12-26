#!/usr/bin/env bash
exec /home/dev/.local/bin/zig cc -target x86_64-linux-gnu.2.31 "$@"
