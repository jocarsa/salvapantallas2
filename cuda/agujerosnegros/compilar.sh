#!/bin/bash

set -e

echo "Compilando galaxias.cu..."

nvcc \
    galaxias.cu \
    -O3 \
    -use_fast_math \
    -std=c++17 \
    -arch=sm_89 \
    -DNDEBUG \
    -o galaxias \
    $(pkg-config --cflags --libs opencv4)

echo ""
echo "Compilación completada correctamente."
echo ""
echo "Ejecutar:"
echo "./galaxias"
