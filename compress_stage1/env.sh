# Stage 1 compression: reuses the GAINS conda env read-only; official 3DGS rasterizer, simple-knn and fused-ssim built into pkgs/.
export S1=/media/kavinder/hdd3/RAM/compress_stage1 E=/media/kavinder/hdd3/RAM/gaussian-splatting/envs/gains
export PATH=$E/bin:$PATH CUDA_HOME=$E PYTHONPATH=$S1/pkgs:$S1:$S1/third_party/nanogs_saliteta/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME=/media/kavinder/hdd3/RAM/gaussian-splatting/torch_cache TMPDIR=$S1/tmp PIP_CACHE_DIR=$S1/tmp/pip
export CC=$E/bin/x86_64-conda-linux-gnu-gcc CXX=$E/bin/x86_64-conda-linux-gnu-g++ NVCC_PREPEND_FLAGS="-ccbin $E/bin/x86_64-conda-linux-gnu-g++" TORCH_CUDA_ARCH_LIST=8.9
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
