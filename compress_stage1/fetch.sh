#!/usr/bin/env bash
. /media/kavinder/hdd3/RAM/compress_stage1/env.sh; cd /media/kavinder/hdd3/RAM/compress_stage1
python zipget.py https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip data/models room/point_cloud/iteration_30000 > logs/fetch_m_room.log 2>&1 &
python zipget.py https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip data/models bicycle/point_cloud/iteration_30000 > logs/fetch_m_bicycle.log 2>&1 &
python zipget.py https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/pretrained/models.zip data/models garden/point_cloud/iteration_30000 > logs/fetch_m_garden.log 2>&1 &
python zipget.py https://storage.googleapis.com/gresearch/refraw360/360_v2.zip data/360_v2 room/images_2 room/sparse room/poses_bounds.npy > logs/fetch_d_room.log 2>&1 &
python zipget.py https://storage.googleapis.com/gresearch/refraw360/360_v2.zip data/360_v2 bicycle/images_4 bicycle/sparse bicycle/poses_bounds.npy > logs/fetch_d_bicycle.log 2>&1 &
python zipget.py https://storage.googleapis.com/gresearch/refraw360/360_v2.zip data/360_v2 garden/images_4 garden/sparse garden/poses_bounds.npy > logs/fetch_d_garden.log 2>&1 &
wait; echo FETCHDONE >> logs/status
