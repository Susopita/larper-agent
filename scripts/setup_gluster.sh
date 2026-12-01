#!/bin/bash
# Despliegue de GlusterFS en segundo plano (prioridad baja: 80/20 con el trabajo).
# Volumen distribuido "stkdata": un brick por nodo en /data/gluster/brick,
# montado en /srv/gfs en todos. No toca el NFS de pc01 ni los trabajos en curso.
# Corre en pc01.
set -u
K="-i /home/trainer/.ssh/labcluster -o BatchMode=yes"
NODES="11 12 13 14 15 16 17"
LOG() { echo "[gluster $(date +%H:%M:%S)] $*"; }
run() { ssh -n $K trainer@192.168.1.$1 "$2"; }

LOG "1/5 instalando glusterfs-server (nice/ionice)"
for ip in $NODES; do
  run $ip "export DEBIAN_FRONTEND=noninteractive; sudo -E nice -n 19 ionice -c3 apt-get install -y -qq glusterfs-server glusterfs-client > /tmp/gluster_apt.log 2>&1; sudo systemctl enable --now glusterd > /dev/null 2>&1; echo \$(hostname) \$(systemctl is-active glusterd)" &
done
wait

LOG "2/5 uniendo nodos al pool"
for ip in $NODES; do [ $ip = 11 ] || sudo gluster peer probe 192.168.1.$ip; done
sleep 5; sudo gluster pool list

LOG "3/5 creando bricks"
for ip in $NODES; do run $ip "sudo mkdir -p /data/gluster/brick"; done
BRICKS=""; for ip in $NODES; do BRICKS="$BRICKS 192.168.1.$ip:/data/gluster/brick"; done
sudo gluster volume info stkdata > /dev/null 2>&1 || sudo gluster volume create stkdata transport tcp $BRICKS force
sudo gluster volume set stkdata performance.cache-size 512MB > /dev/null
sudo gluster volume set stkdata performance.io-thread-count 16 > /dev/null
sudo gluster volume start stkdata 2>/dev/null; sudo gluster volume info stkdata | head -12

LOG "4/5 montando /srv/gfs en todos los nodos"
for ip in $NODES; do
  run $ip "sudo mkdir -p /srv/gfs; grep -q '/srv/gfs' /etc/fstab || echo 'localhost:/stkdata /srv/gfs glusterfs defaults,_netdev,backupvolfile-server=192.168.1.11 0 0' | sudo tee -a /etc/fstab > /dev/null; mountpoint -q /srv/gfs || sudo mount /srv/gfs; sudo chown trainer:trainer /srv/gfs; echo \$(hostname) \$(df -h /srv/gfs | tail -1 | awk '{print \$2, \$4}')" &
done
wait

LOG "5/5 migrando datasets con límite de 25 MB/s (20 % del enlace)"
mkdir -p /srv/gfs/expert
for d in wp_v1 wp_dag1 wp_v2 wp_dag2 wp_v3 wp_dag3 wp_easyHS wp_easyHS2; do
  [ -d /srv/dldata/expert/$d ] || continue
  nice -n 19 ionice -c3 rsync -a --bwlimit=25000 /srv/dldata/expert/$d /srv/gfs/expert/
  LOG "  copiado $d ($(ls /srv/gfs/expert/$d | wc -l) archivos)"
done
LOG "listo: volumen stkdata montado en /srv/gfs, datasets copiados (originales intactos en /srv/dldata)"
