while pgrep -f continue_q1.py > /dev/null; do sleep 20; done
python groups.py --group A5 --L 2 --steps 4000 --lr 2e-3 --seed 1 > /home/claude/runs/log_A5L2_s1.txt 2>&1 &
python groups.py --group A5 --L 1 --steps 4000 --lr 2e-3 --seed 1 > /home/claude/runs/log_A5L1_s1.txt 2>&1
python groups.py --group A5 --L 3 --steps 4000 --lr 2e-3 --seed 1 > /home/claude/runs/log_A5L3_s1.txt 2>&1 &
wait
python groups.py --group A5 --L 2 --d 128 --steps 4000 --lr 2e-3 --seed 0 > /home/claude/runs/log_A5L2_d128.txt 2>&1 &
python groups.py --group S3 --L 2 --steps 4000 --lr 2e-3 --seed 1 > /home/claude/runs/log_S3L2_s1.txt 2>&1
wait
