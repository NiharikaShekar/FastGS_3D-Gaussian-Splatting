@echo off
set PYTHON=C:\fastgs_env\python.exe
set CUDA_VISIBLE_DEVICES=0
cd /d C:\Opt\Niharika\CV\FastGS

echo ======================================== >> training_log.txt
echo TRAINING STARTED %DATE% %TIME% >> training_log.txt
echo ======================================== >> training_log.txt

echo [%TIME%] Training bicycle...
set OAR_JOB_ID=bicycle
%PYTHON% train.py -s ./datasets/mipnerf360/bicycle -i images --eval --densification_interval 500 --optimizer_type default --test_iterations 30000 --grad_abs_thresh 0.0012 >> training_log.txt 2>&1

echo [%TIME%] Training flowers...
set OAR_JOB_ID=flowers
%PYTHON% train.py -s ./datasets/mipnerf360/flowers -i images --eval --densification_interval 500 --optimizer_type default --test_iterations 30000 --dense 0.005 --grad_abs_thresh 0.0015 >> training_log.txt 2>&1

echo [%TIME%] Training garden...
set OAR_JOB_ID=garden
%PYTHON% train.py -s ./datasets/mipnerf360/garden -i images --eval --densification_interval 500 --optimizer_type default --test_iterations 30000 --highfeature_lr 0.02 --loss_thresh 0.06 --grad_abs_thresh 0.0008 >> training_log.txt 2>&1

echo [%TIME%] Training stump...
set OAR_JOB_ID=stump
%PYTHON% train.py -s ./datasets/mipnerf360/stump -i images --eval --densification_interval 500 --optimizer_type default --test_iterations 30000 --dense 0.004 --grad_abs_thresh 0.0015 >> training_log.txt 2>&1

echo [%TIME%] Training treehill...
set OAR_JOB_ID=treehill
%PYTHON% train.py -s ./datasets/mipnerf360/treehill -i images --eval --densification_interval 500 --optimizer_type default --test_iterations 30000 --dense 0.01 --grad_abs_thresh 0.002 >> training_log.txt 2>&1

echo [%TIME%] Training room...
set OAR_JOB_ID=room
%PYTHON% train.py -s ./datasets/mipnerf360/room -i images --eval --densification_interval 500 --optimizer_type default --test_iterations 30000 --highfeature_lr 0.02 --grad_abs_thresh 0.0008 >> training_log.txt 2>&1

echo [%TIME%] Training counter...
set OAR_JOB_ID=counter
%PYTHON% train.py -s ./datasets/mipnerf360/counter -i images --eval --densification_interval 500 --optimizer_type default --test_iterations 30000 --highfeature_lr 0.02 --grad_abs_thresh 0.0008 >> training_log.txt 2>&1

echo [%TIME%] Training kitchen...
set OAR_JOB_ID=kitchen
%PYTHON% train.py -s ./datasets/mipnerf360/kitchen -i images --eval --densification_interval 500 --optimizer_type default --test_iterations 30000 --highfeature_lr 0.02 --grad_abs_thresh 0.0006 >> training_log.txt 2>&1

echo [%TIME%] Training bonsai...
set OAR_JOB_ID=bonsai
%PYTHON% train.py -s ./datasets/mipnerf360/bonsai -i images --eval --densification_interval 500 --optimizer_type default --test_iterations 30000 --highfeature_lr 0.02 --grad_abs_thresh 0.0006 >> training_log.txt 2>&1

echo [%TIME%] Training truck...
set OAR_JOB_ID=truck
%PYTHON% train.py -s ./datasets/tanksandtemples/truck --eval --densification_interval 500 --optimizer_type default --test_iterations 30000 --highfeature_lr 0.04 --grad_abs_thresh 0.0009 --mult 0.7 >> training_log.txt 2>&1

echo [%TIME%] Training train...
set OAR_JOB_ID=train
%PYTHON% train.py -s ./datasets/tanksandtemples/train --eval --densification_interval 500 --optimizer_type default --test_iterations 30000 --highfeature_lr 0.042 --grad_abs_thresh 0.0015 --dense 0.01 --mult 0.7 >> training_log.txt 2>&1

echo [%TIME%] Training playroom...
set OAR_JOB_ID=playroom
%PYTHON% train.py -s ./datasets/db/playroom --eval --densification_interval 500 --optimizer_type default --test_iterations 30000 --highfeature_lr 0.0015 --dense 0.003 --mult 0.7 >> training_log.txt 2>&1

echo [%TIME%] Training drjohnson...
set OAR_JOB_ID=drjohnson
%PYTHON% train.py -s ./datasets/db/drjohnson --eval --densification_interval 500 --optimizer_type default --test_iterations 30000 --highfeature_lr 0.0025 --grad_abs_thresh 0.0012 --dense 0.013 --mult 0.7 >> training_log.txt 2>&1

echo ======================================== >> training_log.txt
echo RENDERING %DATE% %TIME% >> training_log.txt
echo ======================================== >> training_log.txt

echo [%TIME%] Rendering all scenes...
%PYTHON% render.py -m output/bicycle --skip_train >> training_log.txt 2>&1
%PYTHON% render.py -m output/flowers --skip_train >> training_log.txt 2>&1
%PYTHON% render.py -m output/garden --skip_train >> training_log.txt 2>&1
%PYTHON% render.py -m output/stump --skip_train >> training_log.txt 2>&1
%PYTHON% render.py -m output/treehill --skip_train >> training_log.txt 2>&1
%PYTHON% render.py -m output/room --skip_train >> training_log.txt 2>&1
%PYTHON% render.py -m output/counter --skip_train >> training_log.txt 2>&1
%PYTHON% render.py -m output/kitchen --skip_train >> training_log.txt 2>&1
%PYTHON% render.py -m output/bonsai --skip_train >> training_log.txt 2>&1
%PYTHON% render.py -m output/truck --skip_train --mult 0.7 >> training_log.txt 2>&1
%PYTHON% render.py -m output/train --skip_train --mult 0.7 >> training_log.txt 2>&1
%PYTHON% render.py -m output/playroom --skip_train --mult 0.7 >> training_log.txt 2>&1
%PYTHON% render.py -m output/drjohnson --skip_train --mult 0.7 >> training_log.txt 2>&1

echo ======================================== >> training_log.txt
echo METRICS %DATE% %TIME% >> training_log.txt
echo ======================================== >> training_log.txt

echo [%TIME%] Computing metrics...
%PYTHON% metrics.py -m output/bicycle >> training_log.txt 2>&1
%PYTHON% metrics.py -m output/flowers >> training_log.txt 2>&1
%PYTHON% metrics.py -m output/garden >> training_log.txt 2>&1
%PYTHON% metrics.py -m output/stump >> training_log.txt 2>&1
%PYTHON% metrics.py -m output/treehill >> training_log.txt 2>&1
%PYTHON% metrics.py -m output/room >> training_log.txt 2>&1
%PYTHON% metrics.py -m output/counter >> training_log.txt 2>&1
%PYTHON% metrics.py -m output/kitchen >> training_log.txt 2>&1
%PYTHON% metrics.py -m output/bonsai >> training_log.txt 2>&1
%PYTHON% metrics.py -m output/truck >> training_log.txt 2>&1
%PYTHON% metrics.py -m output/train >> training_log.txt 2>&1
%PYTHON% metrics.py -m output/playroom >> training_log.txt 2>&1
%PYTHON% metrics.py -m output/drjohnson >> training_log.txt 2>&1

echo ======================================== >> training_log.txt
echo ALL DONE %DATE% %TIME% >> training_log.txt
echo ======================================== >> training_log.txt
