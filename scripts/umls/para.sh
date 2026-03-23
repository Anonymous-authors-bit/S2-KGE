#!/bin/zsh

# Set default values for fixed parameters
gpus="0,"
max_epochs=8
num_workers=32
model_name_or_path="Pre-trained_models/bert-base-uncased"
accumulate_grad_batches=1
model_class="SSTKGE"
checkpoint="/Wmj/SSTKGE/SSTKGE/output_pretrained/umls/epoch=14-step=699-Eval/hits10=0.78.ckpt"
pretrain=0
bce=0
check_val_every_n_epoch=1
overwrite_cache="--overwrite_cache"
data_dir="dataset/umls"

# Set variable parameters
batch_sizes=(128 256 512)
max_seq_lengths=(16 32 64 128)
max_triplets=(3 5 7 9)
lrs=(1e-5 5e-6 2e-5)

# Loop through all combinations of hyperparameters
for batch_size in "${batch_sizes[@]}"; do
  for max_seq_length in "${max_seq_lengths[@]}"; do
    for max_triplet in "${max_triplets[@]}"; do
      for lr in "${lrs[@]}"; do
        # Define the output file name
        output_file="/Wmj/SSTKGE/SSTKGE/logs/para/${batch_size}_${max_seq_length}_${max_triplet}_${lr}.txt"
        echo "Running with batch_size=$batch_size, max_seq_length=$max_seq_length, max_triplet=$max_triplet, lr=$lr"
        
        # Run the script with current hyperparameters and redirect output to the file
        python main.py --gpus "$gpus" --max_epochs=$max_epochs --num_workers=$num_workers \
          --model_name_or_path "$model_name_or_path" \
          --accumulate_grad_batches $accumulate_grad_batches \
          --model_class $model_class \
          --batch_size $batch_size \
          --checkpoint $checkpoint \
          --pretrain $pretrain \
          --bce $bce \
          --check_val_every_n_epoch $check_val_every_n_epoch \
          $overwrite_cache \
          --data_dir $data_dir \
          --eval_batch_size 256 \
          --max_seq_length $max_seq_length \
          --max_triplet $max_triplet \
          --lr $lr > $output_file 2>&1
        
        echo "Completed: batch_size=$batch_size, max_seq_length=$max_seq_length, max_triplet=$max_triplet, lr=$lr"
      done
    done
  done
done

echo "Hyperparameter tuning completed. Individual results are saved in respective files."

