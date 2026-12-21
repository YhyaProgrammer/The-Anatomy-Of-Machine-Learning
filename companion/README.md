# The Anatomy of Machine Learning
## Companion notebooks and scripts
Extract this folder next to the book. Start with the setup guide on pages 7–11. Use Python 3.12. The reference platform was Linux x86-64 on CPU. Files are versioned at the level of directly used packages. Available wheels can vary by platform.

In an activated virtual environment from this directory run

    python -m pip install -r core.txt
    jupyter lab

Use the notebooks folder, starting with 00. Select the same environment in VS Code. Run each chapter in order with a fresh kernel. Saved stdout shows the reference results. Timings, final decimals, optional notices and out-of-sample scores can differ. When saving your own edits, make a working copy. Figures in Markdown describe the original run and stay fixed when you experiment.

## Extra packages
- Chapter 30 uses boosting.txt. xgboost-cpu is a Linux wheel. For another system install the compatible xgboost distribution in its place.
- Chapters 46–68 use PyTorch. The Linux CPU reference build can be installed with

      python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
      python -m pip install -r neural.txt

- For another platform, use https://pytorch.org/get-started/locally/ to choose a build. Keep a working GPU installation on hosted notebooks.
- Chapters 62–64 add language.txt. Chapter 63 needs a compatible bitsandbytes installation for functional NF4 packing. The demonstration uses ordinary matrix products on decoded values. Optional fused kernels may be unavailable. You can run the other language examples without bitsandbytes by installing only transformers and peft from that file.
- Chapter 68 adds export.txt. Extra ONNX notices about unsupported optional operators or missing torchvision are possible. Check the assertions and your actual output.
- Use python -m pip install -r followed by the relevant file name in the terminal. Restart the kernel after installation.

## Running the exercises
No model downloads, external datasets or API tokens are required for the printed examples after setup. The scripts folder contains one plain Python equivalent per worked notebook. The supplied 69 and 70 workbooks are project assignments for you to complete. W is the full camera workshop.

Run each file in a writable working directory. Several examples create outputs beside the running notebook or in the current directory, including residuals.png, shop.safetensors, workshop_adapter, status_base, status_change, shop.onnx and associated ONNX data. Reruns can replace those files. Keep your own checkpoints in a separate directory.

The reference run used one computational thread for BLAS and OpenMP. On large multi-core hosts, setting OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1 before starting can speed up tiny problems. To avoid optional model-hub lookups after installation, set HF_HUB_OFFLINE to 1 before starting.

## Sources
See the links and credits in the book. The Camera photograph by Lav Varshney is CC0, via scikit-image. Digit images are adaptations of E. Alpaydin and C. Kaynak, Optical Recognition of Handwritten Digits, https://doi.org/10.24432/C50P49 under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). The flower examples use the bundled iris data credited in the book.
