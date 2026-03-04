#!/bin/bash
python train.py --triplet

for i in {0..9}
do
  python test_dino.py --weather_id "$i" --name "multiweather_v1_fusion"
done