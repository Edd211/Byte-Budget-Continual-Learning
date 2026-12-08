set -e
SEEDS=${SEEDS:-"0 1 2"}
EP=${EPOCHS:-5}

for s in $SEEDS; do
  C="--seed $s --epochs $EP --buffer latent"
  A4="--latent-channels 4 --ae-path autoencoder4.pth"

 # python train_der.py $C $A4 --name latent4_full

  # ablation ladder at 4ch / 8-bit
  python train_der.py $C $A4 --insert-first --name ladder1_first
  python train_der.py $C $A4 --insert-first --refresh --name ladder2_refresh
  python train_der.py $C $A4 --insert-first --refresh --dark-mask --name ladder3_darkmask
  python train_der.py $C $A4 --der-l --name derl_4c8b

  # more samples per byte
  python train_der.py $C --latent-channels 4 --bits 4 --ae-path autoencoder4_b4.pth \
      --der-l --name derl_4c4b
  python train_der.py $C --latent-channels 2 --ae-path autoencoder2_b8.pth \
      --der-l --name derl_2c8b

  # diagnostic: autoencoder that saw all classes (upper bound on decoder quality)
  python train_der.py $C --latent-channels 4 --ae-path autoencoder4_all.pth \
      --der-l --name derl_4c8b_aeall
done

python summarize_results.py
