#!/bin/zsh
cd ~/Downloads/truthguard-ml
set -a
source .env
set +a
.venv312/bin/python -m uvicorn truthguard_ml.site:create_app --factory --port 8001
