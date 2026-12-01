#!/bin/bash
# Lanza evaluaciones cuando termina cada entrenamiento (corre en pc01).
K="-i /home/trainer/.ssh/labcluster -o BatchMode=yes"
P=/srv/dldata/pretrained; L=/srv/dldata/expert/logs; R=/srv/dldata/repo/scripts
G="--expert-set steer_gain=2.0 drift_angle=1.0 lookahead_per_speed=0.75"
HS="--expert-set steer_gain=2.5 drift_angle=0.6 lookahead_per_speed=0.75 drift_min_speed=8"
done_spec=0; done_a=0; done_b=0
while [ $((done_spec + done_a + done_b)) -lt 3 ]; do
  if [ $done_spec = 0 ] && grep -q "OK ->" $L/spec_hs.log 2>/dev/null; then
    for s in 11 22 33 44; do
      setsid nohup bash $R/eval_hs.sh $P/spec_hs.pt HS_spec_cut_s$s $s $HS cut=0.5 > /dev/null 2>&1 < /dev/null &
      setsid nohup bash $R/eval_hs.sh $P/spec_hs.pt HS_spec_nocut_s$s $s $HS cut=0 > /dev/null 2>&1 < /dev/null &
      setsid nohup bash $R/eval_hs.sh $P/wp_f.pt HS_wpf_s$s $s $G > /dev/null 2>&1 < /dev/null &
    done
    echo "$(date +%H:%M) spec_hs listo: evaluando"; done_spec=1
  fi
  for spec in "a 12 14" "b 16 13"; do
    set -- $spec; v=done_$1
    if [ "${!v}" = 0 ] && grep -q "OK ->" $L/final_$1.log 2>/dev/null; then
      ssh -n $K trainer@192.168.1.$2 "setsid nohup bash $R/eval_wide.sh $P/final_$1.pt W_final$1_A 1234 $G > /dev/null 2>&1 < /dev/null &"
      ssh -n $K trainer@192.168.1.$3 "setsid nohup bash $R/eval_wide.sh $P/final_$1.pt W_final$1_B 777 $G > /dev/null 2>&1 < /dev/null &"
      for s in 11 22 33 44; do
        ssh -n $K trainer@192.168.1.$3 "setsid nohup bash $R/eval_hs.sh $P/final_$1.pt HS_final$1_s$s $s $HS cut=0.5 > /dev/null 2>&1 < /dev/null &"
      done
      echo "$(date +%H:%M) final_$1 listo: evaluando"; eval "$v=1"
    fi
  done
  sleep 30
done
