CUDA_VISIBLE_DEVICES=0 nohup ./tools/dist_train.sh ./my_config_synapse/fewtd.py 1 >> exp7.log &
CUDA_VISIBLE_DEVICES=1,2 nohup ./tools/dist_train.sh ./my_config_acdc/ukan_all.py 2 >> exp8.log &

CUDA_VISIBLE_DEVICES=0 ./tools/dist_train.sh ./my_config_synapse/ukan.py 1