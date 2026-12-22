#!/usr/bin/env bash
# Запускать на сервере из папки проекта:
#   bash deploy/ec2_setup.sh
# Ставит Docker и запускает API (порт 80) и Streamlit (8501)
set -euo pipefail

if ! command -v docker >/dev/null 2>&1; then
  echo "Ставлю Docker"
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

# swap, чтобы сборка не падала на маленьких серверах
if [ ! -f /swapfile ]; then
  echo "Создаю swap"
  sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
  sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

echo "Запускаю контейнеры"
sudo docker compose -f docker-compose.yml -f deploy/docker-compose.prod.yml up -d --build

IP=$(curl -s --max-time 3 http://checkip.amazonaws.com || echo "<IP-сервера>")
echo
echo "Готово!"
echo "  Сайт:       http://$IP/"
echo "  API docs:   http://$IP/docs"
echo "  Streamlit:  http://$IP:8501"
