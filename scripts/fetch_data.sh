#!/bin/bash
# Junta un dataset repartido entre nodos en ESTE nodo, en paralelo (un rsync por
# nodo origen: usa varios enlaces de 1 Gbps a la vez en vez de solo el de pc01).
# Uso (en el nodo que va a entrenar): fetch_data.sh <nombre_dataset> [ips...]
set -u
name=$1; shift
ips=${*:-"11 12 13 14 15 16 17"}
K="-i /home/trainer/.ssh/intracluster -o BatchMode=yes -o StrictHostKeyChecking=accept-new"
dst=/data/stk/datasets/$name; mkdir -p "$dst"
me=$(hostname -I | tr ' ' '\n' | grep '^192.168.1.' | cut -d. -f4)
t0=$(date +%s)
for ip in $ips; do
  [ "$ip" = "$me" ] && continue
  rsync -a --ignore-existing --exclude '.*' -e "ssh $K" \
    trainer@192.168.1.$ip:/data/stk/datasets/$name/ "$dst/" 2>/dev/null &
done
wait
echo "$(hostname): $name = $(ls "$dst"/*.npz 2>/dev/null | wc -l) episodios, $(du -sh "$dst" | cut -f1) en $(( $(date +%s) - t0 ))s"
