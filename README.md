# Beyond End-to-End Learning: Expert-Inspired Inference for Bridge Bidding
Stanford CS230 Project,
Fall 2026

Chungsuen Stephen Chan,
schan99@stanford.edu
_________________
## Phase 1: SL-ENN

### Training

In `sl.py` set the following (under `__main__`):

        sl_mode = "ENN"
        execute_training = True 

Then run

        python3 sl.py

The generated model is saved in the file `./_sl_enn_log/enn_0000/enn_sl_params/model-enn-sl-*.pt`.
This is a PyTorch model file with weights only.
During training, the model is saved every 10000 steps and numbered sequentially so the last model is the file with the highest number.

The training graph is saved in `./_sl_enn_log/enn_0000/SL_training.png`.

### Evaluation

In `sl.py` set the following (under `__main__`):

        sl_mode = "ENN"
        execute_training = True 

Then run

        python3 sl.py

The card prediction accuracy graph file is saved in `./_sl_enn_log/enn_0000/SL_ENN_accuracy.png` that shows the % of partner cards predicted correctly vs. the bidding length.

## Phase 2: SL-ENN+PNN

### Training

In `sl.py` set the following (under `__main__`):

        sl_mode = "EPNN"
        execute_training = True 

In `config.py` set `enn_model_file` to the trained SL-ENN model file from Phase 1.

Then run

        python3 sl.py

The generated model is saved in the file `./_sl_epnn_log/epnn_0000/epnn_sl_params//model-epnn-sl-*.pt`.
This is a PyTorch model file with weights only.
During training, the model is saved every 10000 steps and numbered sequentially so the last model is the file with the highest number.

The training graph is saved in `./_sl_epnn_log/epnn_0000/EPNN_SL_training.png`.

### Evaluation

In `sl.py` set the following (under `__main__`):

        sl_mode = "ENN"
        execute_training = True 

Then run

        python3 sl.py

The bid prediction accuracy graph file is saved in `./_sl_epnn_log/epnn_0000/SL_EPNN_accuracy.png` that shows the % of bids predicted correctly vs. the bidding length.

## Phase 3: RL-ENN+PNN

### Training

In `config.py`:
 - Set `initial_model_path` to the trained SL-EPNN model file from Phase 2
 - Set `dds_train_file` to the Pgx 3M file

Then run

        python3 ppo.py

The generated model is saved in the file `./_rl_epnn_log/exp_0000/epnn_rl_params/model-epnn-rl-*.pt`.
This is a PyTorch model file with weights only.
During training, the model is saved every 10000 steps and numbered sequentially so the last model is the file with the highest number.

The training curve graph can be found in `./_rl_epnn_log/exp_0000/rl_training.png`.

## Duplicate-Bridge Tournament

Create a CSV file with one row per model.  For example:

        ./_kita_models/bridge_models/model-pretrained-rl-with-fsp.pkl,KITA_RL_BEST
        ./_rl_epnn_log/exp_0000/epnn_rl_params/model-epnn-rl-00000250.pt,MY_RL_EPNN

In `config.py`:
 - Set `dds_eval_file` to the Pgx 500K file

Then run

        python3 evaluate.py

Copy the last part of the output to a CSV file:

    file,, KITA_RL_BEST,MY_RL_EPNN
    ./_kita_models/bridge_models/model-pretrained-rl-with-fsp.pkl , KITA_RL_BEST , 0.0,-1.575500011444092
    ./_rl_epnn_log/exp_0000/epnn_rl_params/model-epnn-rl-00000250.pt , MY_RL_EPNN , 1.553440093994141,0.0

This is the tournament result matrix.