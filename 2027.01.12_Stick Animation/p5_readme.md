# SIGK Project 5: Stick Animation

Text-conditioned diffusion model generating walk and jump animations `[48, 15, 3]`.

## Run
Open `stickman.ipynb` and run all cells (GPU recommended).
Requires: numpy, matplotlib, pillow, pandas, torch.

## Files
- `data/dataset.npz`: preprocessed CMU mocap data
- `data/generated.npz`: 100 generated samples per class
- `data/model.pt`: trained weights
- `outputs/`: plots, animations, experiment table