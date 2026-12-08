set -e
SEEDS=${SEEDS:-"0 1 2"}
EP=${EPOCHS:-5}

for s in $SEEDS; do
  C="--seed $s --epochs $EP"

  # no replay
  python train_der.py $C --buffer none --no-ace --no-cosine --name finetune

  # DER++ 
  python train_der.py $C --buffer raw --no-ace --no-cosine --name raw_derpp
  python train_der.py $C --buffer raw --name raw_full

  # compressed replay (task-1-only autoencoders)
  python train_der.py $C --buffer latent --latent-channels 4 --ae-path autoencoder4.pth \
      --no-ace --no-cosine --recon-prob 0 --name latent4_derpp
  python train_der.py $C --buffer latent --latent-channels 4 --ae-path autoencoder4.pth \
      --name latent4_full
  python train_der.py $C --buffer latent --latent-channels 8 --ae-path autoencoder8.pth \
      --name latent8_full
  python train_der.py $C --buffer latent --latent-channels 4 --ae-path autoencoder4.pth \
      --bn --name latent4_full_bn
done

python summarize_results.py
