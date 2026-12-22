# Деплой на AWS

## 1. Сервер

EC2 → Launch instance:
- Ubuntu 24.04
- t3.small (на t3.micro тоже работает)
- создать key pair, скачать .pem
- в Security group открыть порты 22, 80, 8501

## 2. Копируем проект

```bash
scp -i key.pem -r hotel-cancellation ubuntu@<IP>:~/
```

## 3. Запускаем

```bash
ssh -i key.pem ubuntu@<IP>
cd hotel-cancellation
bash deploy/ec2_setup.sh
```

Скрипт ставит Docker и запускает контейнеры. Через пару минут сайт будет на `http://<IP>/`, Streamlit — на `http://<IP>:8501`.

## Команды

```bash
sudo docker compose ps        # статус
sudo docker compose logs api  # логи
sudo docker compose down      # остановить
```

После защиты не забыть остановить инстанс, иначе AWS продолжит брать деньги.

## Другой вариант

Можно собрать образ и залить в ECR (`deploy/push_to_ecr.sh`), а потом запустить его в App Runner или ECS на порту 8000.
