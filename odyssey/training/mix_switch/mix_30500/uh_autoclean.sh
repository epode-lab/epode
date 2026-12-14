#!/bin/bash
# uh_autoclean.sh (uh; 2026-12-14; standing rule: when space is low, delete the oldest
# checkpoints whose /workspace copy is verified, and log each one). Every 5 min: if /opt has < 200 GB free, delete the OLDEST regular checkpoint file
# /opt/uh/r*_run*/step_*.pt that has its offload marker .ws_<name> (size-verified /workspace copy) and is not among the newest 3 steps and
# not open by any process. One file per round. Log: /opt/uh/DELETION_LOG.txt. Light: df + ls only.
set -u; L=/opt/uh/DELETION_LOG.txt
while true; do
  free=$(df -BG --output=avail /opt | tail -1 | tr -dc 0-9)
  if [ "$free" -lt 200 ]; then
    ls /opt/uh/r*_run*/step_*.pt 2>/dev/null | while read f; do [ -L "$f" ] || echo "$(basename $f | tr -dc 0-9) $f"; done | sort -n > /opt/uh/.autoclean_list
    newest=$(awk '{print $1}' /opt/uh/.autoclean_list | sort -un | tail -3 | tr '\n' ' ')
    while read s f; do
      case " $newest " in *" $s "*) continue;; esac
      [ -e "$(dirname $f)/.ws_$(basename $f)" ] || continue
      busy=0; for p in /proc/[0-9]*/fd; do ls -l $p 2>/dev/null | grep -q -- "$f" && { busy=1; break; }; done; [ $busy = 1 ] && continue
      sz=$(stat -c %s "$f"); rm -f -- "$f" && echo "$(date -u +%FT%TZ) deleted $f ($sz bytes): uh /opt ${free}G free < 200G, /workspace copy verified (.ws marker); standing auto-clean rule (uh_autoclean.sh)" >> $L
      break
    done < /opt/uh/.autoclean_list
  fi
  sleep 300
done
